import numpy as np
import torch
import torch.nn.functional as F

from globals import (
    TARGET_CLASSES,
)
from models.base import _HFClassifier
from models.bert import Bert
from models.llama import Llama
from models.losses import db_loss
from torch.utils.data import WeightedRandomSampler

class _MultiTask(_HFClassifier):
    """Shared encoder for subtask C: target type (multi-class) and identity (multi-label).

    `y` is an indicator matrix: the first len(TARGET_CLASSES) columns one-hot encode
    the target type (group / individual), the rest are the identities. One linear
    head outputs all columns; the target-type columns get softmax + cross-entropy,
    the identity columns a multi-label loss chosen by `identity_loss`:

    - "bce": binary cross-entropy.
    - "db_nofocal" / "db": distribution-balanced loss without / with focal term
      (Wu et al., ECCV 2020; Huang et al., EMNLP 2021), with the settings of Huang
      et al.'s Reuters code (Roche/BalancedLossNLP, train.py "DBloss-noFocal" /
      "DBloss"); constants below. The class-specific bias acts inside the loss only:
      predictions use the raw logits, as in their eval.py.

    With `uncertainty_weighting` the two losses are weighted by learned homoscedastic
    uncertainty (Kendall, Gal & Cipolla, CVPR 2018): sum_i exp(-s_i) * L_i + s_i / 2,
    s = log(sigma^2) per task, trained at `log_vars_lr` without weight decay (the
    encoder's fine-tuning rate would leave them near 0). Without it the losses are summed.

    Mix in before Bert or Llama (cls head).
    """

    n_target_type = len(TARGET_CLASSES)

    # Defaults for subclasses that do not take these as parameters (MultiTaskLlama)
    identity_loss = "bce"
    uncertainty_weighting = True
    log_vars_lr = 1e-2
    class_aware_sampling = True

    def _train_sampler(self, y):
        if not self.class_aware_sampling:
            return None
        labels = np.asarray(y)[:, self.n_target_type :]
        weights = (labels/np.maximum(labels.sum(0), 1)).sum(1)
        return WeightedRandomSampler(weights, num_samples=len(y), replacement=True)
    
    def fit(self, X, y):
        # Identity counts n_i and number of training rows N, for the distribution-balanced loss
        self.identity_freq_ = np.asarray(y)[:, self.n_target_type :].sum(0)
        self.train_num_ = len(y)
        return super().fit(X, y)

    def _prepare_for_training(self, model):
        model = super()._prepare_for_training(model)
        self.log_vars_ = None
        if self.uncertainty_weighting:
            # Registered on the model so it is trained; kept on self for the loss
            model.log_vars = torch.nn.Parameter(torch.zeros(2, device=model.device))
            self.log_vars_ = model.log_vars
        return model

    def _optimizer(self, trainer, model):
        if not self.uncertainty_weighting:
            return None
        # As the Trainer's default AdamW (decay / no-decay groups), plus log_vars at their own rate
        decay = set(trainer.get_decay_parameter_names(model))
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and p is not model.log_vars]
        return torch.optim.AdamW(
            [
                {"params": [p for n, p in params if n in decay], "weight_decay": self.weight_decay},
                {"params": [p for n, p in params if n not in decay], "weight_decay": 0.0},
                {"params": [model.log_vars], "lr": self.log_vars_lr, "weight_decay": 0.0},
            ],
            lr=self.learning_rate,
        )

    def _identity_loss_fn(self, logits, labels):
        if self.identity_loss == "db":
            return db_loss(labels, logits, self.identity_freq_, self.train_num_, focal=True)
        elif self.identity_loss == "db_nofocal":
            return db_loss(labels, logits, self.identity_freq_, self.train_num_, focal=False)
        return F.binary_cross_entropy_with_logits(logits, labels)
   
    def _loss_func(self):
        k = self.n_target_type

        def loss(outputs, labels, **_):
            logits, labels = outputs.logits.float(), labels.float()
            losses = torch.stack([
                F.cross_entropy(logits[:, :k], labels[:, :k].argmax(1)),
                self._identity_loss_fn(logits[:, k:], labels[:, k:]),
            ])
            if not self.uncertainty_weighting:
                return losses.sum()
            s = self.log_vars_
            return (torch.exp(-s) * losses + s / 2).sum()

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
    """Bert with the multi-task head; the loss components can be switched for ablations.

    identity_loss: "bce" | "db_nofocal" | "db"; uncertainty_weighting: learned task
    weights (True) or a plain sum (False); log_vars_lr: their learning rate.
    """

    _output_name = "mt_bert"

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
        training_epochs: int = 3,
        max_seq_length: int = 256,
        train_batch_size: int = 16,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        eval_batch_size: int = 64,
        threshold: float = 0.5,
        save_path: str | None = None,
        load_path: str | None = None,
        use_cuda: bool = False,
        identity_loss: str = "bce",
        uncertainty_weighting: bool = True,
        log_vars_lr: float = 1e-2,
        class_aware_sampling: bool = True,

    ):
        super().__init__(
            model_type=model_type,
            learning_rate=learning_rate,
            training_epochs=training_epochs,
            max_seq_length=max_seq_length,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            weight_decay=weight_decay,
            eval_batch_size=eval_batch_size,
            threshold=threshold,
            save_path=save_path,
            load_path=load_path,
            use_cuda=use_cuda,
        )
        self.identity_loss = identity_loss
        self.uncertainty_weighting = uncertainty_weighting
        self.log_vars_lr = log_vars_lr
        self.class_aware_sampling = class_aware_sampling

class MultiTaskLlama(_MultiTask, Llama):
    _output_name = "mt_llama"