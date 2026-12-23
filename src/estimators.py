"""Build single estimators and voting ensembles from short specs.

Each estimator's settings are resolved in this order, later steps winning:
    1. the defaults of the registered factory
    2. tuned values from a `tune.py` best_params.json (optional)
    3. explicit values (optional)
"""

import json
from functools import partial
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
from models.chain import ChainBert
from models.context import ContextBert, ContextChainBert
from models.context_llama import ContextGenerativeLlama, ContextLlama
from models.generative import GenerativeLlama
from models.multitask import MultiTaskBert
from models.powerset import PowersetBert
from models.relevance import RelevanceLlama
from models.twostep import TwoStepBert, TwoStepContextBert, TwoStepLlama

# name -> factory returning an unfitted estimator with default settings.
# X is raw text, so classic sklearn models get a TF-IDF step in front; their
# settings then use pipeline step names, e.g. `logisticregression__C`.
ESTIMATORS: dict[str, Callable[[], BaseEstimator]] = {
    "bert": Bert,
    "llama": Llama,
    # Instruct model: prompted through its chat template (use prompts/*_chat.txt)
    "qwen": partial(Llama, model_type="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", chat=True),
    # Subtask C (--target target): target type + identity on one shared encoder
    "mt_bert": MultiTaskBert,
    # Subtask C without training (--zero-shot): one yes/no question per label, LM head
    # (Llama: prompts/target_relevance.txt; Qwen, chat template: prompts/target_relevance_chat.txt)
    "br_llama": RelevanceLlama,
    "br_qwen": partial(RelevanceLlama, model_type="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", chat=True),
    # Classifier chain(s) over target type and identities as heads on one encoder (ECC if n_chains > 1)
    "chain_bert": ChainBert,
    # Subtask C as one multi-class problem: each combination of target type and identities is a class
    "lp_bert": PowersetBert,
    # Subtasks A and B: Bert with a context (--context), four injection methods (context_mode)
    "ctx_bert": ContextBert,
    # Subtask C: chain_bert with a context (--context), the same four methods
    "ctx_chain_bert": ContextChainBert,
    # Llama / Qwen (LoRA) with a context (--context), the same four methods ("concat": head=cls only);
    # prompts/*_context*.txt have the {context} placeholder
    "ctx_llama": ContextLlama,
    "ctx_qwen": partial(ContextLlama, model_type="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", chat=True, context_token="<|box_start|>"),
    # Subtask C: gen_llama with a context: append, embed or enhance
    "ctx_gen_llama": ContextGenerativeLlama,
    # Subtask C: generates the target type, then the identities
    "gen_llama": GenerativeLlama,
    # Subtask B in two binary steps: hateful or not, then explicit or implicit
    "two_step_bert": TwoStepBert,
    # The same with a context (--context), the four methods of ctx_bert
    "two_step_ctx_bert": TwoStepContextBert,
    # The same without training (--zero-shot): two questions per comment, LM head
    # (Llama: prompts/hate_speech_twostep.txt; Qwen, chat template: prompts/hate_speech_twostep_chat.txt)
    "two_step_llama": TwoStepLlama,
    "two_step_qwen": partial(TwoStepLlama, model_type="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", chat=True),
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
