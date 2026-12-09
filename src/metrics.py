"""Scores of one run and their mean ± margin of error over runs with different seeds.

Every score is a flat dict `{"<part>/<label>/<metric>": value}`:
- part: the subtask A/B column (`stereotype`, `hate_speech`) or, for subtask C, `target`,
  `identity` and `target_identity`
- label: one class, or `all` for the averages (macro precision, macro recall, micro-F1, macro-F1)
- metric: `precision`, `recall`, `f1` per class; `precision`, `recall` (macro), `micro_f1`, `macro_f1` for `all`

`target_identity` is 0.5 · target + 0.5 · identity for each average, as the official subtask C
score (`task_c_evaluation.py`) does for macro-F1.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

from globals import IDENTITY_CLASSES, TARGET_CLASSES

AVERAGES = ["precision", "recall", "micro_f1", "macro_f1"]


def score(part: str, y_true, y_pred, labels, names=None) -> dict[str, float]:
    """Averages and per-class precision, recall and F1. y: class labels, or indicator rows (multi-label,
    `labels` are then column indices). `names`: the classes' names in the keys (default: `labels`)."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    micro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="micro", zero_division=0)[2]
    out = {f"{part}/all/{m}": float(v) for m, v in zip(AVERAGES, (p, r, micro, f))}
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for i, c in enumerate(labels if names is None else names):
        out.update({f"{part}/{c}/precision": float(p[i]), f"{part}/{c}/recall": float(r[i]), f"{part}/{c}/f1": float(f[i])})
    return out


def score_task_c(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Subtask C on indicator rows (target type, then identities)."""
    k = len(TARGET_CLASSES)
    out = score("target", y_true[:, :k].argmax(1), y_pred[:, :k].argmax(1), list(range(k)), TARGET_CLASSES)
    out.update(score("identity", y_true[:, k:], y_pred[:, k:], list(range(len(IDENTITY_CLASSES))), IDENTITY_CLASSES))
    for m in AVERAGES:
        out[f"target_identity/all/{m}"] = 0.5 * out[f"target/all/{m}"] + 0.5 * out[f"identity/all/{m}"]
    return out


def load_runs(pred_dir, language: str, target: str, labels: list[str] | None = None) -> pd.DataFrame:
    """One row per run (label, seed, scores) from the pipeline's JSON files; the latest run per label and seed."""
    rows = []
    for path in sorted(Path(pred_dir).glob("*.json"), key=lambda p: p.stem[-15:]):  # by time stamp
        config = json.loads(path.read_text())
        if (
            "metrics" not in config["scores"]
            or (config["data"]["language"], config["data"]["target"]) != (language, target)
            or (labels is not None and config["label"] not in labels)
        ):
            continue
        rows.append({"label": config["label"], "seed": config["seed"], **config["scores"]["metrics"]})
    runs = pd.DataFrame(rows).drop_duplicates(["label", "seed"], keep="last")
    if labels is not None:
        runs = runs.set_index("label").loc[[l for l in labels if l in set(runs["label"])]].reset_index()
    return runs


def summarize(runs: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and margin of error (half-width of the t confidence interval) of every score, per label.

    Columns: MultiIndex (score, "mean" | "moe"), plus ("n", "") with the number of seeds.
    """
    groups = runs.drop(columns="seed").groupby("label", sort=False)
    n = groups.size()
    t = stats.t.ppf((1 + confidence) / 2, n - 1)
    mean, sem = groups.mean(), groups.sem()
    moe = sem.mul(t, axis=0)
    out = pd.concat({"mean": mean, "moe": moe}, axis=1).swaplevel(axis=1)
    out = out[[(c, s) for c in mean.columns for s in ("mean", "moe")]]
    out[("n", "")] = n
    return out


def table(runs: pd.DataFrame, per_label: bool = False, metrics: list[str] | None = None) -> pd.DataFrame:
    """Readable "mean ± moe" table: the averages (rows: model, columns: part × average), or with
    `per_label` precision, recall and F1 per class (columns: part × class × metric)."""
    summary = summarize(runs)
    keys = [c for c in summary.columns.get_level_values(0).unique() if c != "n" and (c.split("/")[1] != "all") == per_label]
    if metrics is not None:
        keys = [k for k in keys if k.split("/")[2] in metrics]
    out = pd.DataFrame({
        tuple(k.split("/") if per_label else [k.split("/")[0], k.split("/")[2]]):
            [f"{m:.3f} ± {e:.3f}" for m, e in zip(summary[(k, "mean")], summary[(k, "moe")])]
        for k in keys
    }, index=summary.index)
    out.insert(0, ("n",) + ("",) * (out.columns.nlevels - 1), summary[("n", "")])
    return out
