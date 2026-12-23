"""
Tuning Suite:

Results go to outputs/tuning/<model>_<language>_<inputs>_<target>/ (<model> is
"llama-lm" for the LM head):
    study.db          Optuna study (SQLite); rerunning the same command resumes it
    trials.csv        one row per trial
    best_params.json  best settings, to pass to `pipeline.py --params-file`

Example:
    python src/tune.py --model bert --target stereotype --n-trials 30 --use-cuda
    python src/tune.py --model llama --target stereotype --n-trials 15 --use-cuda
    python src/tune.py --model llama --target stereotype --n-trials 8 --use-cuda \
        --prompt-file prompts/stereotype.txt --set head=lm
    python src/tune.py --model mt_bert --target target --n-trials 20 --use-cuda

Context models with the settings of the model without context (no search, threshold only):
    python src/tune.py --model ctx_bert --context yt_title --set context_mode=concat \
        --set learning_rate=3e-05 ... --fixed --n-trials 1 --use-cuda
    python src/tune.py --model ctx_qwen --context yt_title --set context_mode=embed --set head=lm \
        --prompt-file prompts/stereotype_context_chat.txt --set learning_rate=... --fixed --n-trials 1 --use-cuda
A context method is a different model, so its probabilities are calibrated differently: the
threshold tuned for the model without context does not carry over, and 0.5 would put the
context methods at a disadvantage. --fixed trains once on train and tunes the threshold on dev.

Subtask C (--target target): every trial tunes the identity threshold on dev and is
scored with the official target-identity macro-F1. The study name follows pipeline.py's
run label (e.g. chain_bert-hard-m1), so each chain variant is a separate study.
"""

import argparse
import ctypes
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
from sklearn.metrics import f1_score

from globals import CONTEXTS, INPUTS, SEED, TASKS
from load_data import DataSelector, split_indices, subsample
from estimators import ESTIMATORS
from paths import P_OUT, RAW_DATA_DICT
from pipeline import parse_set, run_label, to_task_c_labels, tune_threshold
from task_c_evaluation import calculate_task_c_metrics

TUNABLE = ["llama", "qwen", "bert", "mt_bert", "chain_bert", "gen_llama", "ctx_bert", "ctx_chain_bert", "ctx_llama", "ctx_qwen", "ctx_gen_llama"]
MODELS = {name: ESTIMATORS[name] for name in TUNABLE}


# ---------------------------------------------------------------- search spaces


def suggest_llama(trial: optuna.Trial) -> dict[str, Any]:
    r = trial.suggest_categorical("r", [8, 16, 32])
    alpha_mult = trial.suggest_categorical("lora_alpha_mult", [1, 2])
    return {
        "learning_rate": trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True),
        "training_epochs": trial.suggest_int("training_epochs", 1, 3),
        "gradient_accumulation_steps": trial.suggest_categorical(
            "gradient_accumulation_steps", [1, 2, 4]
        ),
        "r": r,
        "lora_alpha": r * alpha_mult,
        "lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.1),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }


def suggest_llama_lm(trial: optuna.Trial) -> dict[str, Any]:
    """LM head: the pretrained head already scores the answer words, so LoRA only adapts
    it; lower learning rates. Epochs 1-3, Unsloth's recommended range (default 2)."""
    r = trial.suggest_categorical("r", [8, 16, 32])
    alpha_mult = trial.suggest_categorical("lora_alpha_mult", [1, 2])
    return {
        "learning_rate": trial.suggest_float("learning_rate", 3e-5, 3e-4, log=True),
        "training_epochs": trial.suggest_int("training_epochs", 1, 3),
        "gradient_accumulation_steps": trial.suggest_categorical(
            "gradient_accumulation_steps", [1, 2, 4]
        ),
        "r": r,
        "lora_alpha": r * alpha_mult,
        "lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.1),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }


def suggest_bert(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        # Mosbach et al. (2021) compare 3, 10 and 20 epochs; the class default is their 20.
        # Subtasks A/B have only ~1.5-2k training rows per language
        "training_epochs": trial.suggest_int("training_epochs", 3, 20),
        "train_batch_size": trial.suggest_categorical("train_batch_size", [16, 32]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }

def suggest_mt_bert(trial: optuna.Trial) -> dict[str, Any]:
    """mt_bert (and chain_bert's base). More epochs than bert: in earlier Colab runs (3 epochs)
    the training loss was still falling, and the tuned identity thresholds were very low
    (positive identities still get low probabilities)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        "training_epochs": trial.suggest_int("training_epochs", 8, 20),
        "train_batch_size": trial.suggest_categorical("train_batch_size", [16, 32]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }

def suggest_chain_bert(trial: optuna.Trial) -> dict[str, Any]:
    """mt_bert's space plus the learning rate of the chain weights V (see ChainBert: at the
    encoder's rate they could hardly move from 0). The link order is not tuned: by frequency."""
    return {**suggest_mt_bert(trial), "head_lr": trial.suggest_float("head_lr", 1e-4, 3e-3, log=True)}


class _KeyProbe:
    """Stand-in trial that returns the first allowed value for each suggestion."""
    def suggest_categorical(self, name, choices): return choices[0]
    def suggest_float(self, name, low, high, **kw): return low
    def suggest_int(self, name, low, high, **kw): return low

def tuned_keys(space: str) -> set[str]:
    """Gets the names of the tuned hyperparameters"""
    return set(SEARCH_SPACES[space](_KeyProbe()))

SEARCH_SPACES = {
    "llama": suggest_llama,
    "llama-lm": suggest_llama_lm,
    "qwen-lm": suggest_llama_lm,  # same space as Llama
    "bert": suggest_bert,
    "mt_bert": suggest_mt_bert,
    "chain_bert": suggest_chain_bert,
    "gen_llama": suggest_llama_lm,  # generates the answer with the LM head
}


def space_name(model: str, fixed: dict[str, Any]) -> str:
    """Search space and study-name prefix: "llama-lm" for the LM head, else the model."""
    return f"{model}-lm" if fixed.get("head") == "lm" else model


def study_label(model: str, fixed: dict[str, Any]) -> str:
    """Study-name prefix: pipeline.py's run label, so each multi-task variant gets its own study."""
    return run_label(model, MODELS[model](**fixed).get_params())


# ---------------------------------------------------------------- helpers


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune hyperparameters with Optuna.")

    # Data selection (must match the later pipeline.py run)
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TASKS, default="stereotype")
    p.add_argument("--context", choices=CONTEXTS, default=None, help="Context column next to the text (ctx_* models).")
    p.add_argument(
        "--test-size", type=float, default=0.3, help="Held out, never used here."
    )
    p.add_argument(
        "--dev-size",
        type=float,
        default=0.2,
        help="Fraction of the non-test rows used as dev set.",
    )
    p.add_argument(
        "--sample", type=int, default=None, help="Use only N rows (quick debugging)."
    )

    # Fixed model settings (not tuned)
    p.add_argument("--model", choices=list(MODELS), default="llama")
    p.add_argument("--model-type", default=None, help="HF checkpoint name or path.")
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Llama: fixed per-device batch size (tuned via gradient accumulation).",
    )
    p.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Llama: prompt template with a {text} placeholder (fixed in every trial).",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Fixed model setting (repeatable), e.g. head=lm or verbalizer=\"{...}\".",
    )
    p.add_argument("--use-cuda", action="store_true")

    # Optuna
    p.add_argument(
        "--fixed",
        action="store_true",
        help="No search: one trial with the fixed settings (--set), to tune only the decision threshold on dev.",
    )
    p.add_argument(
        "--space",
        choices=list(SEARCH_SPACES),
        default=None,
        help="Search space and study-name prefix (a key of SEARCH_SPACES). Default: from the model.",
    )
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument(
        "--timeout", type=int, default=None, help="Stop after this many seconds."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: outputs/tuning/<model>_<language>_<inputs>_<target>",
    )

    args = p.parse_args()
    if args.model == "bert" and args.batch_size is not None:
        p.error("--batch-size is tuned for bert; leave it out")
    return args


def fixed_params(args: argparse.Namespace) -> dict[str, Any]:
    """Model settings that stay the same in every trial."""
    # Cli arguments
    fixed = {
        "model_type": args.model_type,
        "max_seq_length": args.max_seq_length,
        "train_batch_size": args.batch_size, # always None for BERT
        # rstrip: a file's final newline would otherwise follow the prompt's cue (as in pipeline.py)
        "prompt": args.prompt_file.read_text().rstrip() if args.prompt_file else None,
        **parse_set(args.set),
    }
    # Check for clash between tuned and fixed hyperparams
    fixed = {k: v for k, v in fixed.items() if v is not None} # remove entries not in cli args
    tuned = set() if args.fixed else tuned_keys(args.space or space_name(args.model, fixed))
    if clash := set(fixed) & tuned:
        raise SystemExit(f"{sorted(clash)} are tuned for {args.model}, don't pass them on the CLI")

    # === Default loop ===
    # Record the defaults actually used, so best_params.json is self-contained. 
    # If not in cli args and not in search space, use default
    defaults = MODELS[args.model]().get_params()
    
    for key in ("model_type", "max_seq_length", "train_batch_size"):
        if (key in defaults) and (key not in tuned):
            fixed.setdefault(key, defaults[key])
    return fixed


def best_threshold(y_true: np.ndarray, p_pos: np.ndarray) -> tuple[float, float]:
    """Threshold on P(second class) that maximizes macro-F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        f1 = f1_score(y_true, (p_pos >= t).astype(int), average="macro")
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Give memory Python freed back to the OS (Linux/glibc only); otherwise the
    # process keeps it reserved and the next model load stacks on top of it
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


# ---------------------------------------------------------------- main


def main() -> None:
    args = parse_args()

    # 1. Data: same test split as pipeline.py, then train/dev from the rest
    X, y, groups = DataSelector().select(
        language=args.language, input_col=args.input, target_col=args.target, context_col=args.context, return_groups=True
    )

    X, y, groups = subsample(X, y, args.sample, SEED, groups)

    task_c = args.target == "target"
    #TODO: Remove test set split, as test set will be provided seperately
    # Both splits by context group: no video title or description is on both sides
    rest, _ = split_indices(y, args.test_size, SEED, groups)
    X_rest, y_rest = X[rest], y[rest]
    train, dev = split_indices(y_rest, args.dev_size, SEED, groups[rest])
    X_train, X_dev, y_train, y_dev = X_rest[train], X_rest[dev], y_rest[train], y_rest[dev]
    print(
        f"[data] {args.language} | input={args.input} | target={args.target} | "
        f"train={len(X_train)} dev={len(X_dev)} (test={len(X) - len(X_rest)} held out)"
    )

    # 2. Study (SQLite, so it can be resumed)
    fixed = fixed_params(args)
    space = args.space or space_name(args.model, fixed)
    prefix = (args.space or study_label(args.model, fixed)) + (f"-{args.context}" if args.context else "")
    name = f"{prefix}_{args.language}_{'+'.join(args.input)}_{args.target}"
    out_dir = args.out_dir or P_OUT / "tuning" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    setup = {
        "model": args.model,
        "language": args.language,
        "input": args.input,
        "target": args.target,
        "context": args.context,
        "fixed": args.fixed,
        "test_size": args.test_size,
        "dev_size": args.dev_size,
        "sample": args.sample,
        "seed": SEED,
        "fixed_params": fixed,
    }

    storage = f"sqlite:///{out_dir / 'study.db'}"
    other = [s for s in optuna.get_all_study_names(storage) if s != name]
    if other:
        raise SystemExit(
            f"{out_dir} already holds a study for another setup ({other[0]}). "
            "Use another --out-dir."
        )
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    if "setup" in study.user_attrs and study.user_attrs["setup"] != setup:
        raise SystemExit(
            f"{out_dir / 'study.db'} was created with a different setup:\n"
            f"  stored:  {study.user_attrs['setup']}\n  current: {setup}\n"
            "Use another --out-dir or delete the old study."
        )
    study.set_user_attr("setup", setup)

    model_cls = MODELS[args.model]
    suggest = (lambda trial: {}) if args.fixed else SEARCH_SPACES[space]
    classes = np.unique(y_train)
    binary = len(classes) == 2

    # 3. Objective: train on train, score macro-F1 on dev
    def objective(trial: optuna.Trial) -> float:
        # Use fixed and trial-suggested hyperparameters
        params = {**fixed, **suggest(trial)}
        trial.set_user_attr("model_kwargs", params)
        print(f"[trial {trial.number}] {params}", flush=True)

        model = model_cls(**params, use_cuda=args.use_cuda)
        try:
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_dev)
        except torch.cuda.OutOfMemoryError:
            trial.set_user_attr("failed", "CUDA out of memory")
            raise optuna.TrialPruned("CUDA out of memory")
        finally:
            model._release()
            free_memory()

        if task_c:
            # Score at the initial identity threshold, then tune it on dev (as pipeline.py does)
            gold = to_task_c_labels(y_dev)
            default = calculate_task_c_metrics(gold, to_task_c_labels(model.decide(proba)))
            threshold = tune_threshold(model, proba, y_dev)
            scores = calculate_task_c_metrics(gold, to_task_c_labels(model.decide(proba, threshold)))
            trial.set_user_attr("dev_macro_f1_default", default["target_identity_macro_f1"])
            trial.set_user_attr("threshold", threshold)
            trial.set_user_attr("dev_scores", scores)
            f1 = scores["target_identity_macro_f1"]
            print(f"[trial {trial.number}] dev scores = {scores} (threshold {threshold})", flush=True)
            return f1

        y_dev_idx = np.searchsorted(classes, y_dev)
        f1_default = f1_score(y_dev_idx, proba.argmax(axis=1), average="macro")
        trial.set_user_attr("dev_macro_f1_default", float(f1_default))

        if binary:
            threshold, f1 = best_threshold(y_dev_idx, proba[:, 1])
            trial.set_user_attr("threshold", threshold)
        else:
            f1 = float(f1_default)
        print(f"[trial {trial.number}] dev macro-F1 = {f1:.4f}", flush=True)
        return f1

    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        gc_after_trial=True,
    )

    # 4. Save results
    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise SystemExit("No trial completed; nothing to save.")

    best = study.best_trial
    params = dict(best.user_attrs["model_kwargs"])
    if "threshold" in best.user_attrs:
        params["threshold"] = best.user_attrs["threshold"]

    # NOTE: Final dictionary structure of tuning
    result = {
        **{k: v for k, v in setup.items() if k != "fixed_params"},
        "best_trial": best.number,
        "n_completed_trials": len(completed),
        "metric": "target_identity_macro_f1" if task_c else "macro_f1",
        "dev_macro_f1": best.value,
        "dev_scores": best.user_attrs.get("dev_scores"),
        "dev_macro_f1_default_threshold": best.user_attrs.get("dev_macro_f1_default"),
        "params": params,
    }
    best_path = out_dir / "best_params.json"
    best_path.write_text(json.dumps(result, indent=2))

    print(f"\n[best] trial {best.number}: dev macro-F1 = {best.value:.4f}")
    print(f"[best] {params}")
    print(f"[save] {best_path}")
    print(f"[save] {out_dir / 'trials.csv'}")


if __name__ == "__main__":
    main()
