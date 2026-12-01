"""Select a dataset, train a classification model (Llama or BERT), and predict on a held-out split.

Example:
    python src/pipeline.py --language EN --input yt_comment --target stereotype
    python src/pipeline.py --language IT --input yt_title yt_comment --target hate_speech --use-cuda
    python src/pipeline.py --model bert --target stereotype --use-cuda
    python src/pipeline.py --model bert --use-cuda \
        --params-file outputs/tuning/bert_EN_yt_comment_stereotype/best_params.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report, f1_score

from globals import INPUTS, SEED, TARGETS
from load_data import DataSelector, split_data, subsample
from models import Bert, Llama
from paths import P_OUT, RAW_DATA_DICT

MODELS = {"llama": Llama, 
          "bert": Bert, 
          "voting_hard": {
              "bert": Bert,
              "llama": Llama
          }}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a classifier and predict on a held-out split."
    )

    # Data selection
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TARGETS, default="stereotype")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument(
        "--sample", type=int, default=None, help="Use only N rows (quick debugging)."
    )

    # Model (settings left unset use the chosen model class's defaults)
    p.add_argument("--model", choices=list(MODELS), default="llama")
    p.add_argument("--model-type", default=None, help="HF checkpoint name or path.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument("--use-cuda", action="store_true")
    p.add_argument(
        "--params-file",
        type=Path,
        default=None,
        help="best_params.json from tune.py; options given here override it.",
    )
    p.add_argument("--save-path", default=None, help="Directory to save the model.")
    p.add_argument(
        "--load-path", default=None, help="Load a saved model instead of training."
    )

    # Llama only
    p.add_argument("--r", type=int, default=None, help="LoRA rank (llama only).")
    p.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="QLoRA (llama only, needs CUDA; on by default, --no-load-in-4bit to disable).",
    )

    args = p.parse_args()
    if args.model != "llama" and (args.r is not None or args.load_in_4bit):
        p.error("--r and --load-in-4bit only apply to --model llama")
    return args


def load_params_file(args: argparse.Namespace) -> dict:
    """Read tuned model settings and check they were tuned for this setup."""
    if args.params_file is None:
        return {}
    tuned = json.loads(args.params_file.read_text())
    if tuned["model"] != args.model:
        raise SystemExit(
            f"{args.params_file} was tuned for --model {tuned['model']}, not {args.model}"
        )
    for key, ours in [
        ("language", args.language),
        ("input", args.input),
        ("target", args.target),
        ("test_size", args.test_size),
    ]:
        if tuned.get(key) != ours:
            print(f"[params] warning: tuned with {key}={tuned.get(key)!r}, running {ours!r}")
    print(f"[params] {args.params_file}: {tuned['params']}")
    return dict(tuned["params"])


def build_model(args: argparse.Namespace):
    kwargs = load_params_file(args)
    cli = {
        "model_type": args.model_type,
        "learning_rate": args.lr,
        "training_epochs": args.epochs,
        "train_batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "use_cuda": args.use_cuda,
        "save_path": args.save_path,
        "load_path": args.load_path,
    }
    if args.model == "llama":
        cli.update(r=args.r, load_in_4bit=args.load_in_4bit)
    # Options given on the command line override the params file
    kwargs.update({k: v for k, v in cli.items() if v is not None})
    return MODELS[args.model](**kwargs)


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
    model = build_model(args)
    print(f"[model] {args.model} | {model.model_type}")
    model.fit(X_train, y_train)

    # 3. Predict
    proba = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"[eval] macro-F1 = {f1_score(y_test, y_pred, average='macro'):.4f}")

    # 4. Save predictions
    out = pd.DataFrame({"text": X_test, "gold": y_test, "pred": y_pred})
    for i, c in enumerate(model.classes_):
        out[f"p_{c}"] = proba[:, i]

    out_dir = P_OUT / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = (
        out_dir / f"{args.model}_{args.language}_{'+'.join(args.input)}_{args.target}_{stamp}.csv"
    )
    out.to_csv(out_path, index=False)
    print(f"[save] predictions -> {out_path}")


if __name__ == "__main__":
    main()
