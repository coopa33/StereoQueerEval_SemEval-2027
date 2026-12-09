import gc

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

from globals import SEED, TARGET_CLASSES
from models.bert import Bert
from models.multitask import _MultiTask


class BranchPipelineBert(ClassifierMixin, BaseEstimator):
    """Subtask C as a pipeline: one Bert predicts the target type g, then one identity
    Bert per target type (trained only on rows with that gold g) predicts the identities.

    `y` is the multi-task indicator matrix (target type one-hot, then identities).
    Routing is hard: a wrong g sends the text to the other branch's identity model.
    All three sub-models share the Bert hyperparameters; with `save_path`/`load_path`
    each one lives in its own subfolder (A/, B0/, B1/).
    """

    _output_name = "branch_bert"
    n_target_type = len(TARGET_CLASSES)
    decide = _MultiTask.decide

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
        head_lr: float = 1e-3,
        training_epochs: int = 8,
        max_seq_length: int = 256,
        train_batch_size: int = 16,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        eval_batch_size: int = 64,
        threshold: float = 0.5,
        save_path: str | None = None,
        load_path: str | None = None,
        seed: int = SEED,
        use_cuda: bool = False,
    ):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.head_lr = head_lr
        self.training_epochs = training_epochs
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.weight_decay = weight_decay
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.save_path = save_path
        self.load_path = load_path
        self.seed = seed
        self.use_cuda = use_cuda

    def _bert(self, sub: str) -> Bert:
        params = self.get_params()
        for key in ("save_path", "load_path"):
            params[key] = None if params[key] is None else f"{params[key]}/{sub}"
        return Bert(**params)

    def _release(self):
        """Drop the sub-models and free their memory (as `_HFClassifier._release`; tune.py calls it)."""
        for attr in ("target_", "branches_"):
            vars(self).pop(attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def fit(self, X, y):
        self._release()
        X, y, k = np.asarray(X), np.asarray(y), self.n_target_type
        g = y[:, :k].argmax(1)
        self.classes_ = np.arange(y.shape[1])
        self.target_ = self._bert("A").fit(X, np.array(TARGET_CLASSES)[g])
        # One identity model per gold target type
        self.branches_ = [self._bert(f"B{j}").fit(X[g == j], y[g == j, k:]) for j in range(k)]
        return self

    def predict_proba(self, X, target=None):
        """[target-type probabilities | identity probabilities of the routed branch].

        Routed by the predicted g, or by the gold g if `target` (n, k one-hot) is given.
        """
        X = np.asarray(X)
        p_target = self.target_.predict_proba(X)  # classes_ sorted = TARGET_CLASSES order
        g = (p_target if target is None else np.asarray(target)).argmax(1)
        # Every branch scores every text, then each row keeps its routed branch's output
        p_identity = np.stack([b.predict_proba(X) for b in self.branches_])[g, np.arange(len(X))]
        return np.concatenate([p_target, p_identity], axis=1)

    def predict(self, X):
        return self.decide(self.predict_proba(X))
