"""Select a dataset, train the Llama classification model, and predict on a held-out split.

Example:
    python src/pipeline.py --language EN --input yt_comment --target stereotype
    python src/pipeline.py --language IT --input yt_title yt_comment --target hate_speech --use-cuda
"""

import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from globals import INPUTS, SEED, TARGETS
from load_data import DataSelector
from models import Llama
from paths import P_OUT, RAW_DATA_DICT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the Llama classifier and predict on a held-out split."
    )

    # Data selection
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--input", nargs="+", choices=INPUTS, default=["yt_comment"])
    p.add_argument("--target", choices=TARGETS, default="stereotype")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument(
        "--sample", type=int, default=None, help="Use only N rows (quick debugging)."
    )

    # Model
    p.add_argument("--model-type", default="unsloth/Llama-3.2-1B")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seq-length", type=int, default=256)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--use-cuda", action="store_true")
    p.add_argument("--save-path", default=None, help="Directory to save the adapter.")
    p.add_argument(
        "--load-path", default=None, help="Load a saved adapter instead of training."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Select data
    X, y = DataSelector().select(
        language=args.language, input_col=args.input, target_col=args.target
    )
    if args.sample is not None:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), size=min(args.sample, len(X)), replace=False)
        X, y = X[idx], y[idx]

    # Stratify when every class has at least 2 rows; otherwise use a plain random split
    _, counts = np.unique(y, return_counts=True)
    stratify = y if counts.min() >= 2 else None
    if stratify is None:
        print(
            f"[data] {int((counts < 2).sum())} class(es) have a single row; "
            "using a non-stratified split"
        )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=stratify, random_state=SEED
    )
    print(
        f"[data] {args.language} | input={args.input} | target={args.target} | "
        f"train={len(X_train)} test={len(X_test)}"
    )

    # 2. Train (or load) the model
    model = Llama(
        model_type=args.model_type,
        learning_rate=args.lr,
        training_epochs=args.epochs,
        train_batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        r=args.r,
        load_in_4bit=args.load_in_4bit,
        use_cuda=args.use_cuda,
        save_path=args.save_path,
        load_path=args.load_path,
    )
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
        out_dir / f"llama_{args.language}_{'+'.join(args.input)}_{args.target}_{stamp}.csv"
    )
    out.to_csv(out_path, index=False)
    print(f"[save] predictions -> {out_path}")


if __name__ == "__main__":
    main()
