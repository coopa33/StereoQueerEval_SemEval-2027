"""
Tuning Suite:

Results go to outputs/tuning/<model>_<language>_<inputs>_<target>/:
    study.db          Optuna study (SQLite); rerunning the same command resumes it
    trials.csv        one row per trial
    best_params.json  best settings, to pass to `pipeline.py --params-file`

Example:
    python src/tune.py --model bert --target stereotype --n-trials 30 --use-cuda
    python src/tune.py --model llama --target stereotype --n-trials 15 --use-cuda
"""

import argparse
import ctypes
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
from sklearn.metrics import f1_score

from globals import INPUTS, SEED, TARGETS
from memdebug import log_memory, start_watcher
from load_data import DataSelector, split_data, subsample
from models import Bert, Llama
from paths import P_OUT, RAW_DATA_DICT

MODELS = {"llama": Llama, "bert": Bert}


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


def suggest_bert(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        "training_epochs": trial.suggest_int("training_epochs", 2, 5),
        "train_batch_size": trial.suggest_categorical("train_batch_size", [16, 32]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }

class _KeyProbe:
    """Stand-in trial that returns the first allowed value for each suggestion."""
    def suggest_categorical(self, name, choices): return choices[0]
    def suggest_float(self, name, low, high, **kw): return low
    def suggest_int(self, name, low, high, **kw): return low

def tuned_keys(model: str) -> set[str]:
    """Gets the names of the tuned hyperparameters"""
    return set(SEARCH_SPACES[model](_KeyProbe()))

SEARCH_SPACES = {"llama": suggest_llama, "bert": suggest_bert}


# ---------------------------------------------------------------- helpers


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune hyperparameters with Optuna.")

    # Data selection (must match the later pipeline.py run)
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TARGETS, default="stereotype")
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
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Llama only; on by default.",
    )
    p.add_argument("--use-cuda", action="store_true")
    p.add_argument(
        "--debug-memory",
        action="store_true",
        help="Print where RAM grows (stack traces + per-batch RAM during prediction).",
    )

    # Optuna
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
    if args.model != "llama" and args.load_in_4bit:
        p.error("--load-in-4bit only applies to --model llama")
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
        "load_in_4bit": args.load_in_4bit if args.model == "llama" else None,
    }
    # Check for clash between tuned and fixed hyperparams
    fixed = {k: v for k, v in fixed.items() if v is not None} # remove entries not in cli args
    tuned = tuned_keys(args.model)
    if clash := set(fixed) & tuned:
        raise SystemExit(f"{sorted(clash)} are tuned for {args.model}, don't pass them on the CLI")

    # === Default loop ===
    # Record the defaults actually used, so best_params.json is self-contained. 
    # If not in cli args and not in search space, use default
    defaults = MODELS[args.model]().get_params()
    
    for key in ("model_type", "max_seq_length", "train_batch_size", "load_in_4bit"):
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
    if args.debug_memory:
        os.environ["MEM_DEBUG"] = "1"  # read by models.py
        start_watcher()

    # 1. Data: same test split as pipeline.py, then train/dev from the rest
    X, y = DataSelector().select(
        language=args.language, input_col=args.input, target_col=args.target
    )

    X, y = subsample(X, y, args.sample, SEED)

    #TODO: Remove test set split, as test set will be provided seperately
    X_rest, _, y_rest, _ = split_data(X, y, args.test_size, SEED)
    X_train, X_dev, y_train, y_dev = split_data(X_rest, y_rest, args.dev_size, SEED)
    print(
        f"[data] {args.language} | input={args.input} | target={args.target} | "
        f"train={len(X_train)} dev={len(X_dev)} (test={len(X) - len(X_rest)} held out)"
    )

    # 2. Study (SQLite, so it can be resumed)
    name = f"{args.model}_{args.language}_{'+'.join(args.input)}_{args.target}"
    out_dir = args.out_dir or P_OUT / "tuning" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed = fixed_params(args)
    setup = {
        "model": args.model,
        "language": args.language,
        "input": args.input,
        "target": args.target,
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
    suggest = SEARCH_SPACES[args.model]
    classes = np.unique(y_train)
    binary = len(classes) == 2

    # 3. Objective: train on train, score macro-F1 on dev
    def objective(trial: optuna.Trial) -> float:
        # Use fixed and trial-suggested hyperparameters
        params = {**fixed, **suggest(trial)}
        trial.set_user_attr("model_kwargs", params)
        print(f"[trial {trial.number}] {params}", flush=True)

        model = model_cls(**params, use_cuda=args.use_cuda)
        log_memory("trial start")
        try:
            model.fit(X_train, y_train)
            log_memory("after load + train")
            proba = model.predict_proba(X_dev)
            log_memory("after predict")
        except torch.cuda.OutOfMemoryError:
            trial.set_user_attr("failed", "CUDA out of memory")
            raise optuna.TrialPruned("CUDA out of memory")
        finally:
            model._release()
            del model
            free_memory()
            log_memory("after release + trim")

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
        "dev_macro_f1": best.value,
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
