"""Subtask C as one multi-class problem: the label powerset (Tsoumakas & Katakis, 2007)."""

import numpy as np

from models.bert import Bert
from models.multitask import _MultiTask


class PowersetBert(Bert):
    """Bert over the label powerset of subtask C: every combination of target type and identities
    in the training labels (an indicator row, as in `_MultiTask`) is one class, and one softmax
    picks the whole answer. A combination never seen in training cannot be predicted.

    `predict_proba` gives, like `gen_llama`, the indicator row of the most likely combination, so
    the identity threshold has no effect.
    """

    _output_name = "lp_bert"
    n_target_type = _MultiTask.n_target_type
    decide = _MultiTask.decide
    predict = _MultiTask.predict

    def fit(self, X, y):
        self.combos_, codes = np.unique(np.asarray(y), axis=0, return_inverse=True)
        return super().fit(X, codes.ravel())

    def predict_proba(self, X):
        return self.combos_[super().predict_proba(X).argmax(1)].astype(float)
