from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from globals import INPUTS, TARGETS, TARGET_CLASSES, IDENTITY_CLASSES
from paths import P_RAW, RAW_DATA_DICT
from task_c_evaluation import parse_label
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit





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

    def _groups_identities_subtask_c(self, series: pd.Series):
        parsed = series[series != "none"].map(parse_label)
        groups = parsed.map(lambda x: x[0])
        identities = parsed.map(lambda x: x[1])
        return groups, identities 
    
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
    ):
        """Return (X, y) for a language / input / target combination.

        `input_col` can be one column or several. With several, the fields are
        joined into one text, each prefixed with its column name, e.g.
        "yt_title: ...\\nyt_comment: ...".

        For `target`, rows with `none` (non-hateful) are dropped and y is an
        indicator matrix over TARGET_LABELS.
        """
        # Concatenate if necessary, handle incorrect input selection
        cols = [input_col] if isinstance(input_col, str) else list(input_col)
        unknown = [c for c in cols if c not in INPUTS]
        if unknown:
            raise ValueError(f"Unknown input column(s) {unknown}; choose from {INPUTS}")
        if target_col not in TARGETS:
            raise ValueError(f"Unknown target {target_col!r}; choose from {TARGETS}")

        df = self.load_frame(language)
        df = df.dropna(subset=cols + [target_col])

        
        if target_col == "target":
            # If subtask C, remove rows with "none" and create group and identity target labels
            df = df.loc[df[target_col] != "none"]
            groups, identities = self._groups_identities_subtask_c(df["target"])

            # Make sure that labels are ordered according to indices in X
            groups = groups.reindex(df.index)
            identities = identities.reindex(df.index)

            # create group array and multi-label binary arrays
            y_groups = groups.astype(str).to_numpy()
            self.mlb_ = MultiLabelBinarizer(classes=IDENTITY_CLASSES)
            y_identities = self.mlb_.fit_transform(identities)

        else:
            y = df[target_col].astype(str).to_numpy()

        if len(cols) == 1:
            X = df[cols[0]].astype(str)
        else:
            X = df[cols].astype(str).apply(
                lambda row: "\n".join(f"{c}: {row[c]}" for c in cols), axis=1
            )
        
        if target_col == "target":
            # For multi-label, return group and identity label arrays for 2-step classification
            return X.to_numpy(), y_groups, y_identities
        
        return X.to_numpy(), y



def split_data(
    X: np.ndarray, y: np.ndarray, test_size: float, seed: int, multi_label: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test split, stratified by label when every class has >= 2 rows.

    Multi-label y is stratified using iterated stratification. Used by both `pipeline.py` and `tune.py`, so with the same `test_size` and
    `seed` the specified stratification type will hold out exactly the same test rows.
    """
    if multi_label:
        msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        idx_train, idx_test = next(msss.split(X, y))
        X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]
        return X_train, X_test, y_train, y_test
    
    strat = y[:, 0] if y.ndim == 2 else y
    _, counts = np.unique(strat, return_counts=True)
    stratify = strat if counts.min() >= 2 else None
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
    # Subtask A and B data selection test
    selector = DataSelector()
    X, y = selector.select(
        language="EN", input_col="yt_comment", target_col="stereotype"
    )
    print(X.shape, y.shape, np.unique(y, return_counts=True))
    print(X[0])

    # Subtask C data selection test
    X, y_group, y_identity = selector.select(language="EN", input_col="yt_comment", target_col="target")
    X_train, X_test, y_train, y_test = split_data(X, y_group, test_size=0.2, seed=42, multi_label=False)
    print(y_train)
    print(f"Length of group label training vector: {len(y_train)}")
    print(f"Length of group label test vector: {len(y_test)}")

    X_train, X_test, y_train, y_test = split_data(X, y_identity, test_size=0.2, seed=42, multi_label=True)
    print(y_train)
    print(y_train)
    print(f"Length of identity label training vector: {len(y_train)}")
    print(f"Length of identity label test vector: {len(y_test)}")

