import numpy as np
import torch
import torch.nn.functional as F

from globals import TARGET_CLASSES
from models.base import _HFClassifier
from models.bert import Bert


class _MultiTask(_HFClassifier):
    """Shared encoder for subtask C: target type (multi-class) and identity (multi-label).

    `y` is an indicator matrix: the first len(TARGET_CLASSES) columns one-hot encode
    the target type (group / individual), the rest are the identities. One linear
    head outputs all columns; the target-type columns get softmax + cross-entropy,
    the identity columns sigmoid + binary cross-entropy; the two losses are summed.

    Mix in before Bert.
    """

    n_target_type = len(TARGET_CLASSES)

    def _loss_func(self):
        k = self.n_target_type

        def loss(outputs, labels, **_):
            logits, labels = outputs.logits.float(), labels.float()
            return F.cross_entropy(logits[:, :k], labels[:, :k].argmax(1)) + F.binary_cross_entropy_with_logits(
                logits[:, k:], labels[:, k:]
            )

        return loss

    def _proba(self, logits):
        k = self.n_target_type
        return torch.cat([torch.softmax(logits[:, :k], dim=-1), torch.sigmoid(logits[:, k:])], dim=1)

    def predict(self, X):
        return self.decide(self.predict_proba(X))

    def decide(self, proba, threshold: float | None = None):
        """Indicator matrix from `predict_proba` output: argmax target type; identities
        >= threshold (default `self.threshold`), at least the top one."""
        threshold = self.threshold if threshold is None else threshold
        k, rows = self.n_target_type, np.arange(len(proba))
        pred = np.zeros(proba.shape, dtype=int)
        pred[rows, proba[:, :k].argmax(1)] = 1
        pred[:, k:] = proba[:, k:] >= threshold
        pred[rows, k + proba[:, k:].argmax(1)] = 1
        return pred


class MultiTaskBert(_MultiTask, Bert):
    """Bert with the multi-task head (Bert's settings)."""

    _output_name = "mt_bert"
