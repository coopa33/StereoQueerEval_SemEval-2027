"""Select a dataset, train a classifier or voting ensemble, and predict on a held-out split.

Estimator settings: class defaults, overridden by a tune.py params file,
overridden by --set KEY=VALUE.

Example:
    python src/pipeline.py --language EN --input yt_comment --target stereotype
    python src/pipeline.py --language IT --input yt_title yt_comment --target hate_speech --use-cuda
    python src/pipeline.py --model bert --use-cuda --set learning_rate=3e-5 --set training_epochs=4
    python src/pipeline.py --model bert --use-cuda \
        --params-file outputs/tuning/bert_EN_yt_comment_stereotype/best_params.json
    python src/pipeline.py --model tfidf_logreg --set logisticregression__C=10
    python src/pipeline.py --use-cuda --prompt-file prompts/stereotype.txt --set head=lm
    python src/pipeline.py --model mt_bert --target target --use-cuda

    # Ensemble: --estimator NAME=TYPE[:PARAMS_FILE], --set NAME__PARAM=VALUE
    python src/pipeline.py --voting soft --use-cuda \
        --estimator bert=bert:outputs/tuning/bert_EN_yt_comment_stereotype/best_params.json \
        --estimator llama=llama --estimator tfidf=tfidf_logreg \
        --set llama__r=16 --set tfidf__logisticregression__C=10 --weights 2 2 1
"""

import argparse
import ast
import hashlib
import inspect
import json
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score

from estimators import ESTIMATORS, build_ensemble, build_estimator, load_tuned
from globals import CONTEXTS, IDENTITY_CLASSES, INPUTS, SEED, TARGET_CLASSES, TASKS
from load_data import DataSelector, split_data, subsample
from metrics import score, score_task_c
from paths import P_OUT, P_RAW, RAW_DATA_DICT
from task_c_evaluation import calculate_task_c_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a classifier or voting ensemble and predict on a held-out split."
    )

    #TODO: Add config flag which takes in an experiment config, to replace all cli arguments

    # Data selection
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TASKS, default="stereotype")
    p.add_argument(
        "--context",
        choices=CONTEXTS,
        default=None,
        help="Context column passed next to the input (ctx_bert): X becomes [text, context] pairs.",
    )
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument(
        "--sample", type=int, default=None, help="Use only N rows (quick debugging)."
    )

    # Single model
    p.add_argument("--model", choices=list(ESTIMATORS), default="llama")
    p.add_argument(
        "--params-file",
        type=Path,
        default=None,
        help="best_params.json from tune.py; --set values override it.",
    )

    # Ensemble (enabled by --voting)
    p.add_argument(
        "--voting",
        choices=["hard", "soft"],
        default=None,
        help="Train a voting ensemble of the --estimator entries instead of --model.",
    )
    p.add_argument(
        "--estimator",
        action="append",
        default=[],
        metavar="NAME=TYPE[:PARAMS_FILE]",
        help=f"Ensemble member (repeatable). TYPE is one of {list(ESTIMATORS)}.",
    )
    p.add_argument(
        "--weights", nargs="+", type=float, default=None, help="One weight per --estimator."
    )

    # Settings
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Estimator setting (repeatable). Ensemble: NAME__KEY=VALUE.",
    )
    p.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Prompt template with a {text} placeholder, for estimators that take a prompt.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Training seed (weight init, data order). The train/test split always uses the global SEED.",
    )
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="Train on a bootstrap sample of the training split (drawn with --seed), e.g. for ensembles.",
    )
    p.add_argument(
        "--zero-shot",
        action="store_true",
        help="No training: score the pretrained model (llama with head=lm and a prompt) on the validation split.",
    )
    p.add_argument("--use-cuda", action="store_true")
    p.add_argument("--save-path", default=None, help="Directory to save the model.")
    p.add_argument(
        "--load-path", default=None, help="Load a saved model instead of training."
    )

    args = p.parse_args()
    if args.target == "target" and args.voting is not None:
        p.error("--voting does not support multi-label --target target")
    if args.voting is None and (args.estimator or args.weights):
        p.error("--estimator and --weights need --voting")
    if args.voting is not None:
        if not args.estimator:
            p.error("--voting needs at least one --estimator")
        if args.params_file is not None:
            p.error("with --voting, give params files as --estimator NAME=TYPE:PARAMS_FILE")
        if args.weights is not None and len(args.weights) != len(args.estimator):
            p.error("--weights needs one value per --estimator")
    return args


def parse_value(raw: str) -> Any:
    """'3e-5' -> 3e-05, 'False' -> False, '(1, 2)' -> (1, 2); anything else stays a string."""
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def parse_set(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        out[key] = parse_value(raw)
    return out


def parse_estimator(item: str) -> dict[str, Any]:
    """'bert=bert:path/best_params.json' -> spec dict for build_ensemble."""
    name, sep, rest = item.partition("=")
    type_, _, params_file = rest.partition(":")
    if not sep or not name or not type_:
        raise SystemExit(f"--estimator expects NAME=TYPE[:PARAMS_FILE], got {item!r}")
    return {"name": name, "type": type_, "params_file": params_file or None, "params": {}}


def check_params_file(spec: dict[str, Any], args: argparse.Namespace) -> None:
    """Fail if the file was tuned for another model, warn if for other data."""
    if spec["params_file"] is None:
        return
    tuned = load_tuned(spec["params_file"], spec["type"])
    for key, ours in [
        ("language", args.language),
        ("input", args.input),
        ("target", args.target),
    ]:
        if tuned.get(key) != ours:
            print(
                f"[params] warning: {spec['params_file']} tuned with "
                f"{key}={tuned.get(key)!r}, running {ours!r}"
            )


def add_run_settings(spec: dict[str, Any], args: argparse.Namespace, subdir: str | None) -> None:
    """Pass --use-cuda/--prompt-file/--save-path/--load-path to estimators that accept them.

    --set values win. In an ensemble each member saves/loads in its own subfolder.
    """
    accepted = ESTIMATORS[spec["type"]]().get_params()
    run = {
        "use_cuda": args.use_cuda or None,
        "seed": args.seed,
        # rstrip: a file's final newline would otherwise follow the prompt's cue (e.g. "Answer:")
        "prompt": args.prompt_file.read_text().rstrip() if args.prompt_file else None,
        "save_path": args.save_path,
        "load_path": args.load_path,
    }
    for key, value in run.items():
        if value is None:
            continue
        if key not in accepted:
            if key not in ("use_cuda", "seed"):
                print(f"[params] note: {spec.get('name', spec['type'])} has no {key}; ignored")
            continue
        if subdir is not None and key in ("save_path", "load_path"):
            value = str(Path(value) / subdir)
        spec["params"].setdefault(key, value)


def run_label(name: str, params: dict[str, Any]) -> str:
    """Tell LM-head runs and multi-task variants apart in logs, file names and tuning studies."""
    label = f"{name}-lm" if params.get("head") == "lm" else name
    if "identity_loss" in params:
        label += f"-{params['identity_loss']}" + ("-uw" if params["uncertainty_weighting"] else "")
        label += "-cas" if params["class_aware_sampling"] else ""
    label += "-sp" if params.get("stack_prop") else ""
    label += f"-{params['n_shots']}shot" if params.get("n_shots") else ""
    label += f"-{params['context_mode']}" if "context_mode" in params else ""
    label += f"-{params['routing']}" if "routing" in params else ""
    if "conditioning" in params:
        label += f"-{params['conditioning']}-tf{params['teacher_forcing']}"
    if "n_chains" in params:
        label += f"-{params['propagation']}-m{params['n_chains']}"
    return label


def to_task_c_labels(y) -> list[str]:
    """Indicator rows (target type, then identities) -> "group_l,g" strings."""
    k = len(TARGET_CLASSES)
    return [
        f"{TARGET_CLASSES[row[:k].argmax()]}_"
        + ",".join(c for c, v in zip(IDENTITY_CLASSES, row[k:]) if v)
        for row in y
    ]


def build_model(args: argparse.Namespace) -> tuple[Any, str]:
    """Return the estimator and a short label for logs and file names."""
    overrides = parse_set(args.set)

    if args.voting is None:
        spec = {"type": args.model, "params_file": args.params_file, "params": overrides}
        check_params_file(spec, args)
        add_run_settings(spec, args, subdir=None)
        model = build_estimator(spec["type"], spec["params_file"], spec["params"])
        label = run_label(args.model, model.get_params()) + ("-tuned" if args.params_file else "")
        return model, label + ("-boot" if args.bootstrap else "")

    specs = [parse_estimator(item) for item in args.estimator]
    by_name = {spec["name"]: spec for spec in specs}
    for key, value in overrides.items():
        name, sep, param = key.partition("__")
        if not sep or name not in by_name:
            raise SystemExit(
                f"--set {key}: with --voting use NAME__KEY, NAME one of {list(by_name)}"
            )
        by_name[name]["params"][param] = value
    for spec in specs:
        if spec["type"] not in ESTIMATORS:
            raise SystemExit(
                f"--estimator {spec['name']}: unknown type {spec['type']!r}; "
                f"choose from {list(ESTIMATORS)}"
            )
        check_params_file(spec, args)
        add_run_settings(spec, args, subdir=spec["name"])

    label = f"{args.voting}-{'+'.join(by_name)}"
    return build_ensemble(specs, voting=args.voting, weights=args.weights), label


def run_config(args: argparse.Namespace, model: Any, label: str, n_train: int, n_test: int) -> dict[str, Any]:
    """Everything needed to rerun and trace a prediction file: CLI, resolved settings, data, code, environment."""
    data_file = P_RAW / RAW_DATA_DICT[args.language]
    git = lambda *cmd: subprocess.run(["git", *cmd], capture_output=True, text=True).stdout.strip()
    return {
        "label": label,
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        # Final settings after class defaults, params file and --set (incl. full prompt text, head, verbalizer)
        "estimator": {"class": type(model).__name__, "params": model.get_params()},
        "data": {
            "file": data_file.name,
            "sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
            "language": args.language,
            "input": args.input,
            "target": args.target,
            "context": args.context,
            "test_size": args.test_size,
            "sample": args.sample,
            "seed": SEED,
            "n_train": n_train,
            "n_test": n_test,
        },
        "code": {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))},
        "environment": {
            **{pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "bitsandbytes", "scikit-learn", "datasets")},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }


# Subtask C: identity threshold searched on the held-out split, by identity macro-F1
# (the target-type half of the official score does not depend on it)
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def tune_threshold(model: Any, proba: np.ndarray, y: np.ndarray) -> float:
    """Identity threshold with the best identity macro-F1 on (proba, y); the lowest one on ties."""
    k = len(TARGET_CLASSES)
    f1 = [f1_score(y[:, k:], model.decide(proba, t)[:, k:], average="macro", zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(f1))])


def main() -> None:
    args = parse_args()

    # 1. Select data
    X, y, groups = DataSelector().select(
        language=args.language, input_col=args.input, target_col=args.target, context_col=args.context, return_groups=True
    )
    X, y, groups = subsample(X, y, args.sample, SEED, groups)
    task_c = args.target == "target"
    # By context group: no video title or description is in both train and test
    X_train, X_test, y_train, y_test = split_data(X, y, args.test_size, SEED, groups)
    if args.bootstrap:
        idx = np.random.default_rng(args.seed).integers(0, len(X_train), len(X_train))
        X_train, y_train = X_train[idx], y_train[idx]
    print(
        f"[data] {args.language} | input={args.input} | target={args.target} | "
        f"train={len(X_train)} test={len(X_test)}"
    )

    # 2. Train (or load) the model
    model, label = build_model(args)
    if args.zero_shot:
        model.set_params(load_path=model.model_type)  # the pretrained model, no adapter
        label += "-zeroshot"
    if args.context:
        label += f"-{args.context}"
    print(f"[model] {label} | {model}")
    model.fit(X_train, y_train)

    # 3. Predict (hard voting has no probabilities)
    proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    if task_c:
        # Tune the identity threshold on this split; keep the scores at the initial one for comparison
        threshold = {"initial": model.threshold, "tuned": tune_threshold(model, proba, y_test)}
        untuned = calculate_task_c_metrics(to_task_c_labels(y_test), to_task_c_labels(model.decide(proba)))
        model.set_params(threshold=threshold["tuned"])
        print(f"[eval] identity threshold {threshold['initial']} -> {threshold['tuned']} (best identity macro-F1)")
        for metric, value in untuned.items():
            print(f"[eval] at threshold {threshold['initial']}: {metric} = {value:.4f}")
        y_pred = model.decide(proba)
    else:
        y_pred = model.predict(X_test)
    names = TARGET_CLASSES + IDENTITY_CLASSES if task_c else model.classes_
    report = dict(y_true=y_test, y_pred=y_pred, target_names=[str(c) for c in names], zero_division=0)
    print(classification_report(**report))
    scores: dict[str, Any] = {"classification_report": classification_report(**report, output_dict=True)}
    if task_c:
        y_gold = None
        if "target" in inspect.signature(model.predict_proba).parameters:
            # Identities conditioned on / routed by the gold target type: the upper bound. The gap
            # to identity_macro_f1 (predicted target type) is what target-type errors cost
            y_gold = to_task_c_labels(model.decide(model.predict_proba(X_test, target=y_test[:, : len(TARGET_CLASSES)])))
        scores["metrics"] = score_task_c(y_test, y_pred)
        y_test, y_pred = to_task_c_labels(y_test), to_task_c_labels(y_pred)
        scores.update(calculate_task_c_metrics(y_test, y_pred))
        if y_gold is not None:
            scores["identity_macro_f1_gold_target"] = calculate_task_c_metrics(y_test, y_gold)["identity_macro_f1"]
    else:
        scores["macro_f1"] = float(f1_score(y_test, y_pred, average="macro"))
        scores["metrics"] = score(args.target, y_test, y_pred, [str(c) for c in model.classes_])
    for metric, value in scores.items():
        if metric not in ("classification_report", "metrics"):
            print(f"[eval] {metric} = {value:.4f}")

    # 4. Save predictions
    out = pd.DataFrame({"text": X_test[:, 0] if args.context else X_test, "gold": y_test, "pred": y_pred})
    if args.context:
        out.insert(1, "context", X_test[:, 1])
    if proba is not None:
        for i, c in enumerate(names):
            out[f"p_{c}"] = proba[:, i]

    out_dir = P_OUT / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = (
        out_dir / f"{label}_{args.language}_{'+'.join(args.input)}_{args.target}_seed{args.seed}_{stamp}.csv"
    )
    out.to_csv(out_path, index=False)
    print(f"[save] predictions -> {out_path}")

    # 5. Save the run config and scores next to the predictions (same name, .json)
    config = run_config(args, model, label, 0 if args.zero_shot else len(X_train), len(X_test))
    config["seed"] = args.seed
    config["classes"] = [str(c) for c in names]  # order of the p_* columns
    config["scores"] = scores
    if task_c:
        # model.threshold (in estimator params) is now the tuned one; pass it with --set threshold=... to reuse
        config["threshold"] = {
            **threshold,
            "tuned_on": "this run's test split",
            "metric": "identity_macro_f1",
            "grid": [float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1]), 0.01],
            "scores_at_initial": untuned,
        }
    # Learned task weights of the multi-task models: s = log(sigma^2) for (target type, identity)
    log_vars = getattr(model, "log_vars_", None)
    config["log_vars"] = None if log_vars is None else log_vars.detach().cpu().tolist()
    out_path.with_suffix(".json").write_text(json.dumps(config, indent=2, default=str))
    print(f"[save] config -> {out_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
