from collections.abc import Mapping, Sequence  # abstract types for the type hints (any dict-like / list-like)
from pathlib import Path  # file system paths as objects (path / "file.tsv")

import numpy as np  # arrays; X and y are returned as numpy arrays
import pandas as pd  # reads the TSV into a DataFrame
from sklearn.model_selection import StratifiedGroupKFold  # stratified split that keeps every group on one side
from sklearn.preprocessing import MultiLabelBinarizer  # list of labels per row -> 0/1 indicator row

from globals import CONTEXTS, INPUTS, TASKS, TARGET_CLASSES, IDENTITY_CLASSES  # context columns, allowed input columns, target columns and subtask C classes
from paths import P_RAW, RAW_DATA_DICT  # data/raw folder and the language -> TSV file name mapping
from task_c_evaluation import parse_label  # parses a subtask C label such as "group_l,g" into ("group", ["l", "g"])

class DataSelector:  # loads one language's TSV and returns (X, y) for a chosen input and target
    """Select raw (X, y) data by language, input column(s) and target column.

    Tokenization is left to the model wrappers in `models.py`, so the returned
    arrays can be passed straight to `fit` / `predict` or to sklearn utilities
    such as `cross_val_score` and `GridSearchCV`.
    """

    def __init__(  # constructor; both arguments have defaults, so DataSelector() works as is
        self,  # the instance being created
        raw_data_dict: Mapping[str, str | Path] = RAW_DATA_DICT,  # language code -> file name, e.g. "EN" -> "StereoQueerEval_EN_training.tsv"
        data_dir: Path = P_RAW,  # folder that holds those files (data/raw)
    ):  # end of the signature
        self.raw_data_dict = raw_data_dict  # store the mapping for load_frame
        self.data_dir = data_dir  # store the folder for load_frame

    def load_frame(self, language: str) -> pd.DataFrame:  # read the whole TSV of one language
        """Load the full training TSV for one language, without duplicate rows."""
        if language not in self.raw_data_dict:  # language code not in the mapping (e.g. a typo)
            raise ValueError(  # stop with a readable error
                f"Unknown language {language!r}; choose from {list(self.raw_data_dict)}"  # names the bad code and the valid ones
            )  # end of the error
        path = self.data_dir / self.raw_data_dict[language]  # full path: data/raw/<file of this language>
        df = pd.read_csv(path, sep="\t")  # read it as tab-separated values; first line = column names
        return df.drop_duplicates().reset_index(drop=True)  # drop rows that repeat another row in every column; index 0..n-1 again

    def select(  # pick the input text(s) and the label column, and return them as arrays
        self,  # the DataSelector instance
        language: str,  # "EN", "IT", "NL" or "FA"
        input_col: str | Sequence[str] = "yt_comment",  # one text column, or several to join
        target_col: str = "stereotype",  # label column: stereotype (A), hate_speech (B) or target (C)
        context_col: str | None = None,  # yt_title / yt_description: passed next to the text (ctx_bert); None = text only
        return_groups: bool = False,  # also return the context group of every row (for split_data / subsample)
    ):  # returns (X, y), or (X, y, groups)
        """Return (X, y) for a language / input / target combination.

        `input_col` can be one column or several. With several, the fields are
        joined into one text, each prefixed with its column name, e.g.
        "yt_title: ...\\nyt_comment: ...".

        For `target`, rows with `none` (non-hateful) are dropped and y is an
        indicator matrix over TARGET_CLASSES + IDENTITY_CLASSES: the target type
        (exactly one), then the identities (one or more).

        With `context_col`, X has two columns, [text, context]. An empty context is
        "" and keeps its row, so the rows (and the split) are the same as without it.

        With `return_groups`, also the context group of every row (`context_groups`),
        for `split_data` and `subsample`.
        """
        # Concatenate if necessary, handle incorrect input selection
        cols = [input_col] if isinstance(input_col, str) else list(input_col)  # always a list of column names from here on
        unknown = [c for c in cols if c not in INPUTS]  # requested input columns that do not exist
        if unknown:  # at least one bad column name
            raise ValueError(f"Unknown input column(s) {unknown}; choose from {INPUTS}")  # stop with the valid choices
        if target_col not in TASKS:  # bad target column name
            raise ValueError(f"Unknown target {target_col!r}; choose from {TASKS}")  # stop with the valid choices

        df = self.load_frame(language)  # the full table of this language
        df = df.dropna(subset=cols + [target_col])  # drop rows with an empty input text or an empty label


        if target_col == "target":  # subtask C: multi-label target type + identities
            # Subtask C: drop "none" rows; "group_l,g" -> ["group", "l", "g"] -> indicator row
            df = df.loc[df[target_col] != "none"]  # keep only hateful comments (the others have no target)
            labels = df[target_col].map(parse_label).map(lambda p: [p[0], *p[1]])  # "group_l,g" -> ("group", ["l","g"]) -> ["group","l","g"]
            y = MultiLabelBinarizer(classes=TARGET_CLASSES + IDENTITY_CLASSES).fit_transform(labels)  # one 0/1 column per class, in this fixed order: [group, individual, l, g, b, t, q, i, a, nb, lgbtqia+]
        else:  # subtasks A and B: one class per row
            y = df[target_col].astype(str).to_numpy()  # the labels as strings, e.g. "yes"/"no"

        if len(cols) == 1:  # a single input column
            X = df[cols[0]].astype(str)  # its texts as strings
        else:  # several input columns
            X = df[cols].astype(str).apply(  # build one text per row from the selected columns
                lambda row: "\n".join(f"{c}: {row[c]}" for c in cols), axis=1  # "yt_title: ...\nyt_comment: ..."; axis=1 = per row
            )  # end of apply

        X = X.to_numpy()  # texts as a numpy array
        if context_col is not None:  # a context column was requested
            context = df[context_col].fillna("").astype(str)  # its texts; an empty one becomes "" (the row is kept, not dropped)
            X = np.stack([X, context.to_numpy()], axis=1)  # X as (n, 2): [text, context] per row
        if return_groups:  # the caller splits or subsamples by context group
            return X, y, context_groups(df)  # plus one group id per row
        return X, y  # X, plus the labels (1-D array, or 2-D indicator matrix for C)


def context_groups(df: pd.DataFrame) -> np.ndarray:  # one group id per row of df
    """Group id per row: rows that share a non-empty yt_title or yt_description are in one
    group, also through other rows (connected components), so a split by group puts no
    title or description on both sides. A row without either is its own group."""
    parent = np.arange(len(df))  # union-find: every row starts as its own group

    def find(i):  # the root (group id) of row i
        while parent[i] != i:  # not the root yet
            parent[i] = parent[parent[i]]  # path halving: point to the grandparent (keeps the trees flat)
            i = parent[i]  # go up one step
        return i  # the root

    for col in CONTEXTS:  # yt_title, then yt_description
        values = df[col].astype("string").str.strip().replace("", pd.NA)  # the context texts; empty or blank -> missing (links nothing)
        for rows in values.groupby(values).indices.values():  # positions of the rows with the same text (missing values are left out)
            for r in rows[1:]:  # every further row with this text
                parent[find(r)] = find(rows[0])  # joins the group of the first one
    return np.array([find(i) for i in range(len(df))])  # the root of every row = its group id


def iterative_group_split(  # multi-label: iterative stratification with groups as the units
    y: np.ndarray, test_size: float, seed: int, groups: np.ndarray  # y: indicator matrix; groups: context group per row
) -> tuple[np.ndarray, np.ndarray]:  # returns idx_train, idx_test
    """Iterative stratification (Sechidis, Tsoumakas & Vlahavas, 2011) that assigns whole groups
    instead of single rows. Each part (train / test) wants its share (1 - test_size / test_size)
    of the rows and of the positives of every label. Repeatedly the label with the fewest
    positives in not yet assigned groups is taken; each of those groups (in random order) goes
    to the part that still wants the most positives of that label (ties: the most rows, then
    random), and its rows and positives count against that part's wants. Groups without any
    positive go to the part that still wants the most rows."""
    rng = np.random.default_rng(seed)  # random group order and tie-breaking, reproducible by seed
    _, g = np.unique(groups, return_inverse=True)  # group number 0..G-1 of every row
    counts = np.zeros((g.max() + 1, y.shape[1]))  # positives per group and label
    np.add.at(counts, g, y)  # add every row's indicator row to its group
    sizes = np.bincount(g)  # rows per group
    shares = np.array([1 - test_size, test_size])  # share of train and test
    want = shares[:, None] * counts.sum(0)  # positives each part still wants, per label (2, n_labels)
    want_rows = shares * len(y)  # rows each part still wants
    part = np.full(len(sizes), -1)  # part of every group: 0 train, 1 test, -1 not assigned yet
    left = counts.copy()  # positives of the groups not assigned yet

    def assign(i, j):  # put group i into part j
        part[i] = j  # remember the part
        want[j] -= counts[i]  # its positives count against the part's wants
        want_rows[j] -= sizes[i]  # and its rows
        left[i] = 0  # no longer unassigned

    while left.any():  # some unassigned group still has a positive
        remaining = left.sum(0)  # positives per label in the unassigned groups
        label = np.flatnonzero(remaining)[remaining[remaining > 0].argmin()]  # the label with the fewest (but some) left
        for i in rng.permutation(np.flatnonzero(left[:, label])):  # the unassigned groups with this label, in random order
            assign(i, np.lexsort((rng.random(2), -want_rows, -want[:, label]))[0])  # most wanted label, then rows, then random
    for i in rng.permutation(np.flatnonzero(part < 0)):  # groups without any positive, in random order
        assign(i, np.lexsort((rng.random(2), -want_rows))[0])  # the part that wants the most rows (ties: random)
    return np.flatnonzero(part[g] == 0), np.flatnonzero(part[g] == 1)  # rows of train, rows of test


def split_indices(  # row indices of the train and test parts, the same every time for the same seed
    y: np.ndarray, test_size: float, seed: int, groups: np.ndarray  # test_size: fraction held out; groups: context group per row
) -> tuple[np.ndarray, np.ndarray]:  # returns idx_train, idx_test
    """Stratified split by context group: every group is entirely in train or in test, so no
    yt_title / yt_description of a test row occurs in train; the test size is about `test_size`
    (whole groups). Multi-label y: `iterative_group_split`. Otherwise stratified by the label:
    test is one of round(1 / test_size) folds of StratifiedGroupKFold."""
    if y.ndim == 2:  # subtask C: indicator matrix
        return iterative_group_split(y, test_size, seed, groups)  # balance every label, not only the combinations
    folds = StratifiedGroupKFold(n_splits=round(1 / test_size), shuffle=True, random_state=seed)  # e.g. 5 folds for test_size 0.2
    return next(folds.split(y, y, groups))  # the first fold is the test part, the other folds the train part


def split_data(  # split (X, y) into train and test, the same way every time for the same seed
    X: np.ndarray, y: np.ndarray, test_size: float, seed: int, groups: np.ndarray  # test_size: fraction held out; groups: context group per row
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # returns X_train, X_test, y_train, y_test
    """Train/test split by context group (`split_indices`). Used by both `pipeline.py` and `tune.py`,
    so with the same `test_size` and `seed` they hold out exactly the same test rows."""
    idx_train, idx_test = split_indices(y, test_size, seed, groups)  # row indices of the two parts
    return X[idx_train], X[idx_test], y[idx_train], y[idx_test]  # the four parts


def subsample(  # take a random subset of rows, for quick test runs (pipeline --sample N)
    X: np.ndarray, y: np.ndarray, n: int | None, seed: int, groups: np.ndarray  # n: rows to keep (None = all); groups: context group per row
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # returns the smaller X, y and groups
    """Keep a random subset of `n` rows (for quick debugging runs); None keeps all."""
    if n is None:  # no subsampling requested
        return X, y, groups  # return everything unchanged
    idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)  # n distinct random row indices (at most all rows), reproducible by seed
    return X[idx], y[idx], groups[idx]  # the same rows of X, y and groups

if __name__ == "__main__":  # only runs with `python src/load_data.py`, not on import
    # Subtask A and B data selection test
    selector = DataSelector()  # default mapping and data/raw folder
    X, y = selector.select(  # subtask A data
        language="EN", input_col="yt_comment", target_col="stereotype"  # English comments, stereotype labels
    )  # end of the call
    print(X.shape, y.shape, np.unique(y, return_counts=True))  # number of rows and the count per class
    print(X[0])  # the first text, to check it looks right

    # Subtask C data selection test
    X, y, groups = selector.select(language="EN", input_col="yt_comment", target_col="target", return_groups=True)  # English hateful comments with indicator rows, and their context groups
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=42, groups=groups)  # 80/20 split by context group, iteratively stratified per label
    print(y_train[:5])  # first five indicator rows of the training part
    print(f"train={len(y_train)} test={len(y_test)}")  # sizes of both parts

