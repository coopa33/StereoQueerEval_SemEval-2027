"""Subtask B in two binary steps: hateful or not, then, for hateful comments, explicit or implicit.

Both models return [P(no), P(hate) P(explicit | hate), P(hate) P(implicit | hate)] and decide
step by step: "no" if P(hate) < threshold (0.5), otherwise the more likely kind of hate. The second
step only matters for comments the first step calls hateful.
"""

import numpy as np
from scipy.special import softmax
from sklearn.utils.multiclass import unique_labels

from models.base import _HFClassifier
from models.bert import Bert
from models.context import ContextBert
from models.relevance import RelevanceLlama


def _two_step(p_hate, p_kind):
    """(n, 3) class probabilities from P(hate) (n,) and [P(explicit), P(implicit)] given hate (n, 2)."""
    return np.column_stack([1 - p_hate, p_hate[:, None] * p_kind])


class _TwoStep:
    def predict(self, X):
        p = self.predict_proba(X)  # classes_: no, yes_explicit, yes_implicit
        return np.where(1 - p[:, 0] >= self.threshold, self.classes_[1 + p[:, 1:].argmax(1)], self.classes_[0])


class TwoStepBert(_TwoStep, Bert):
    """Two Berts with the same settings: step 1 (hateful or not) on every training row, step 2
    (explicit or implicit) on the hateful rows only."""

    step = Bert  # the model of each step

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = unique_labels(y)
        hate = y != self.classes_[0]
        self.step1_ = self.step(**self.get_params()).fit(X, np.where(hate, "yes", "no"))
        self.step2_ = self.step(**self.get_params()).fit(X[hate], y[hate])
        return self

    def predict_proba(self, X):
        return _two_step(self.step1_.predict_proba(X)[:, 1], self.step2_.predict_proba(X))


class TwoStepContextBert(TwoStepBert, ContextBert):
    """`two_step_bert` with a context (`--context`): both steps are `ContextBert`s with the same
    `context_mode`."""

    step = ContextBert


class TwoStepLlama(_TwoStep, RelevanceLlama):
    """Two questions per comment, read from the LM head like `br_llama`, without training
    (`--zero-shot`); prompts/hate_speech_twostep.txt (Llama) or _chat.txt (Qwen)."""

    _output_name = "two_step_llama"
    questions = [
        "Is the comment hateful towards LGBTQIA+ people?\n"
        "Reply with exactly one lowercase word, yes or no, and nothing else.",
        "Suppose the comment is hateful towards LGBTQIA+ people. Is the hate explicit (openly hateful, "
        "for example insults, slurs, threats or dehumanising language) or implicit (hateful in an indirect "
        "way, for example through irony, sarcasm, coded language or insinuation)?\n"
        "Reply with exactly one lowercase word, explicit or implicit, and nothing else.",
    ]
    words = ["no", "yes", "explicit", "implicit"]

    def fit(self, X, y):
        self.question_examples_ = [""] * len(self.questions)  # zero-shot: no examples
        return _HFClassifier.fit(self, X, y)  # loads the pretrained model (load_path)

    def predict_proba(self, X):
        z = _HFClassifier.predict_proba(self, X).reshape(len(X), 2, 4)
        return _two_step(softmax(z[:, 0, :2], -1)[:, 1], softmax(z[:, 1, 2:], -1))
