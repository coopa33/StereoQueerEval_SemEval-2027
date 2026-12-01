from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from globals import INPUTS, TARGETS
from paths import P_RAW, RAW_DATA_DICT


class DataSelector:
    """Select raw (X, y) data by language, input column(s) and target column.

    Tokenization is left to the model wrappers in `models.py`, so the returned
    arrays can be passed straight to `fit` / `predict` or to sklearn utilities
    such as `cross_val_score` and `GridSearchCV`.
    """

    def __init__(
        self,
        raw_data_dict: Mapping[str, str | Path] = RAW_DATA_DICT,
        data_dir: Path = P_RAW,
    ):
        self.raw_data_dict = raw_data_dict
        self.data_dir = data_dir

    def load_frame(self, language: str) -> pd.DataFrame:
        """Load the full training TSV for one language."""
        if language not in self.raw_data_dict:
            raise ValueError(
                f"Unknown language {language!r}; choose from {list(self.raw_data_dict)}"
            )
        path = self.data_dir / self.raw_data_dict[language]
        return pd.read_csv(path, sep="\t")

    def select(
        self,
        language: str,
        input_col: str | Sequence[str] = "yt_comment",
        target_col: str = "stereotype",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (X, y) for a language / input / target combination.

        `input_col` can be one column or several. With several, the fields are
        joined into one text, each prefixed with its column name, e.g.
        "yt_title: ...\\nyt_comment: ...".
        """
        cols = [input_col] if isinstance(input_col, str) else list(input_col)
        unknown = [c for c in cols if c not in INPUTS]
        if unknown:
            raise ValueError(f"Unknown input column(s) {unknown}; choose from {INPUTS}")
        if target_col not in TARGETS:
            raise ValueError(f"Unknown target {target_col!r}; choose from {TARGETS}")

        df = self.load_frame(language)
        df = df.dropna(subset=cols + [target_col])

        if len(cols) == 1:
            X = df[cols[0]].astype(str)
        else:
            X = df[cols].astype(str).apply(
                lambda row: "\n".join(f"{c}: {row[c]}" for c in cols), axis=1
            )
        y = df[target_col].astype(str)

        return X.to_numpy(), y.to_numpy()



def split_data(
    X: np.ndarray, y: np.ndarray, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test split, stratified by label when every class has >= 2 rows.

    Used by both `pipeline.py` and `tune.py`, so with the same `test_size` and
    `seed` they hold out exactly the same test rows.
    """
    _, counts = np.unique(y, return_counts=True)
    stratify = y if counts.min() >= 2 else None
    if stratify is None:
        print(
            f"[data] {int((counts < 2).sum())} class(es) have a single row; "
            "using a non-stratified split"
        )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=stratify, random_state=seed
    )
    return X_train, X_test, y_train, y_test


def subsample(
    X: np.ndarray, y: np.ndarray, n: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Keep a random subset of `n` rows (for quick debugging runs); None keeps all."""
    if n is None:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx], y[idx]

if __name__ == "__main__":
    selector = DataSelector()
    X, y = selector.select(
        language="EN", input_col="yt_comment", target_col="stereotype"
    )
    print(X.shape, y.shape, np.unique(y, return_counts=True))
    print(X[0])
