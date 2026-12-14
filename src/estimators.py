"""Build single estimators and voting ensembles from short specs.

Each estimator's settings are resolved in this order, later steps winning:
    1. the defaults of the registered factory
    2. tuned values from a `tune.py` best_params.json (optional)
    3. explicit values (optional)
"""

import json
from pathlib import Path
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from models.bert import Bert
from models.llama import Llama
from models.branch_heads import BranchHeadsBert
from models.branch_pipeline import BranchPipelineBert
from models.chain import ChainBert
from models.conditioned import ConditionedBert
from models.context import ContextBert
from models.generative import GenerativeLlama
from models.multitask import MultiTaskBert, MultiTaskLlama

# name -> factory returning an unfitted estimator with default settings.
# X is raw text, so classic sklearn models get a TF-IDF step in front; their
# settings then use pipeline step names, e.g. `logisticregression__C`.
ESTIMATORS: dict[str, Callable[[], BaseEstimator]] = {
    "bert": Bert,
    "llama": Llama,
    "qwen": lambda: Llama(model_type="unsloth/Qwen2.5-7B-Instruct-bnb-4bit"),
    # Subtask C (--target target): target type + identity on one shared encoder
    "mt_bert": MultiTaskBert,
    "mt_llama": MultiTaskLlama,
    # Subtask C, target type -> identity: pipeline with one identity Bert per target type,
    # one identity head per target type, one identity head conditioned on it, generative Llama
    "branch_bert": BranchPipelineBert,
    "bh_bert": BranchHeadsBert,
    "cond_bert": ConditionedBert,
    # Classifier chain(s) over target type and identities as heads on one encoder (ECC if n_chains > 1)
    "chain_bert": ChainBert,
    # Subtasks A and B: Bert with a context (--context), four injection methods (context_mode)
    "ctx_bert": ContextBert,
    "gen_llama": GenerativeLlama,
    "tfidf_logreg": lambda: make_pipeline(
        TfidfVectorizer(), LogisticRegression(max_iter=1000)
    ),
    "tfidf_nb": lambda: make_pipeline(TfidfVectorizer(), ComplementNB()),
}


def load_tuned(params_file: str | Path, type: str) -> dict[str, Any]:
    """Read a tune.py best_params.json and check it was tuned for `type`."""
    tuned = json.loads(Path(params_file).read_text())
    if tuned["model"] != type:
        raise ValueError(
            f"{params_file} was tuned for {tuned['model']!r}, not {type!r}"
        )
    return tuned


def build_estimator(
    type: str,
    params_file: str | Path | None = None,
    params: dict[str, Any] | None = None,
) -> BaseEstimator:
    """Defaults, overridden by a tuned params file, overridden by `params`.

    `set_params` raises on unknown parameter names, so typos fail loudly.
    """
    if type not in ESTIMATORS:
        raise ValueError(f"Unknown estimator {type!r}; choose from {list(ESTIMATORS)}")
    est = ESTIMATORS[type]()
    resolved: dict[str, Any] = {}
    if params_file is not None:
        resolved.update(load_tuned(params_file, type)["params"])
    resolved.update(params or {})
    return est.set_params(**resolved)


def build_ensemble(
    estimators: list[dict[str, Any]],
    voting: str = "soft",
    weights: list[float] | None = None,
) -> VotingClassifier:
    """estimators: [{"name": ..., "type": ..., "params_file": ..., "params": {...}}, ...]

    Soft voting needs `predict_proba` on every estimator.
    """
    names = [spec["name"] for spec in estimators]
    if len(set(names)) != len(names):
        raise ValueError(f"Estimator names must be unique, got {names}")
    named = [
        (
            spec["name"],
            build_estimator(spec["type"], spec.get("params_file"), spec.get("params")),
        )
        for spec in estimators
    ]
    return VotingClassifier(named, voting=voting, weights=weights)
