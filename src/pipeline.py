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

    # Ensemble: --estimator NAME=TYPE[:PARAMS_FILE], --set NAME__PARAM=VALUE
    python src/pipeline.py --voting soft --use-cuda \
        --estimator bert=bert:outputs/tuning/bert_EN_yt_comment_stereotype/best_params.json \
        --estimator llama=llama --estimator tfidf=tfidf_logreg \
        --set llama__r=16 --set tfidf__logisticregression__C=10 --weights 2 2 1
"""

import argparse
import ast
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from estimators import ESTIMATORS, build_ensemble, build_estimator, load_tuned
from globals import INPUTS, SEED, TARGET_LABELS, TARGETS
from load_data import DataSelector, decode_target, split_data, subsample, target_strings
from metrics import calculate_task_c_metrics
from paths import P_OUT, RAW_DATA_DICT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a classifier or voting ensemble and predict on a held-out split."
    )

    #TODO: Add config flag which takes in an experiment config, to replace all cli arguments

    # Data selection
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TARGETS, default="stereotype")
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
    p.add_argument("--use-cuda", action="store_true")
    p.add_argument("--save-path", default=None, help="Directory to save the model.")
    p.add_argument(
        "--load-path", default=None, help="Load a saved model instead of training."
    )

    args = p.parse_args()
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
    """Pass --use-cuda/--save-path/--load-path to estimators that accept them.

    --set values win. In an ensemble each member saves/loads in its own subfolder.
    """
    accepted = ESTIMATORS[spec["type"]]().get_params()
    run = {
        "use_cuda": args.use_cuda or None,
        "save_path": args.save_path,
        "load_path": args.load_path,
    }
    for key, value in run.items():
        if value is None:
            continue
        if key not in accepted:
            if key != "use_cuda":
                print(f"[params] note: {spec.get('name', spec['type'])} has no {key}; ignored")
            continue
        if subdir is not None and key != "use_cuda":
            value = str(Path(value) / subdir)
        spec["params"].setdefault(key, value)


def build_model(args: argparse.Namespace) -> tuple[Any, str]:
    """Return the estimator and a short label for logs and file names."""
    overrides = parse_set(args.set)

    if args.voting is None:
        spec = {"type": args.model, "params_file": args.params_file, "params": overrides}
        check_params_file(spec, args)
        add_run_settings(spec, args, subdir=None)
        return build_estimator(spec["type"], spec["params_file"], spec["params"]), args.model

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


def main() -> None:
    args = parse_args()

    # 1. Select data
    X, y = DataSelector().select(
        language=args.language, input_col=args.input, target_col=args.target
    )
    X, y = subsample(X, y, args.sample, SEED)
    X_train, X_test, y_train, y_test = split_data(X, y, args.test_size, SEED)
    print(
        f"[data] {args.language} | input={args.input} | target={args.target} | "
        f"train={len(X_train)} test={len(X_test)}"
    )

    # 2. Train (or load) the model
    model, label = build_model(args)
    print(f"[model] {label} | {model}")
    model.fit(X_train, y_train)

    # 3. Predict (hard voting has no probabilities)
    proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    if y_test.ndim == 2:  # multi-label target
        # Exactly one scope and at least one identity per row, as the task requires
        y_pred = decode_target(proba, model.threshold)
        names = TARGET_LABELS
        print(classification_report(y_test, y_pred, target_names=names, zero_division=0))
        y_test, y_pred = target_strings(y_test), target_strings(y_pred)
        s = calculate_task_c_metrics(y_test, y_pred)
        print(
            f"[eval] macro-F1 = {s['target_identity_macro_f1']:.4f} (official subtask C: "
            f"target {s['target_macro_f1']:.4f}, identity {s['identity_macro_f1']:.4f})"
        )
    else:
        y_pred = model.predict(X_test)
        names = model.classes_
        print(classification_report(y_test, y_pred, zero_division=0))
        print(f"[eval] macro-F1 = {f1_score(y_test, y_pred, average='macro'):.4f}")

    # 4. Save predictions
    out = pd.DataFrame({"text": X_test, "gold": y_test, "pred": y_pred})
    if proba is not None:
        for i, c in enumerate(names):
            out[f"p_{c}"] = proba[:, i]

    out_dir = P_OUT / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = (
        out_dir / f"{label}_{args.language}_{'+'.join(args.input)}_{args.target}_{stamp}.csv"
    )
    out.to_csv(out_path, index=False)
    print(f"[save] predictions -> {out_path}")


if __name__ == "__main__":
    main()
