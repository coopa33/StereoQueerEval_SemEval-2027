import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from globals import SEED
from models.multitask import MultiTaskBert


class BranchHead(nn.Module):
    """Replaces the model's Linear(d, k + n) classification head: a target-type head
    and one identity head per target type, output [t (k) | i_0 (n) | ... | i_{k-1} (n)]."""

    def __init__(self, head: nn.Linear, k: int):
        super().__init__()
        d, n = head.in_features, head.out_features - k
        self.target = nn.Linear(d, k)
        self.identity = nn.ModuleList(nn.Linear(d, n) for _ in range(k))
        self.to(head.weight.device, head.weight.dtype)

    def forward(self, h):
        return torch.cat([self.target(h)] + [head(h) for head in self.identity], dim=-1)


class BranchHeadsBert(MultiTaskBert):
    """MultiTaskBert with one identity head per target type (group / individual).

    Training: each example's identity loss goes only to the head of its gold target
    type (logits routed per row before `_identity_loss_fn`, so every `identity_loss`
    works unchanged); the encoder learns from all examples.

    Inference, `routing`: "soft" mixes the heads' sigmoids by P(g|x); "hard" takes the
    head of the predicted (argmax) target type. `predict_proba(X, target=gold)` routes
    by the gold one-hot target type instead (upper bound).
    """

    _output_name = "bh_bert"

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
        identity_loss: str = "bce",
        uncertainty_weighting: bool = False,
        log_vars_lr: float = 1e-2,
        class_aware_sampling: bool = False,
        routing: str = "soft",
    ):
        super().__init__(
            model_type=model_type,
            learning_rate=learning_rate,
            head_lr=head_lr,
            training_epochs=training_epochs,
            max_seq_length=max_seq_length,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            weight_decay=weight_decay,
            eval_batch_size=eval_batch_size,
            threshold=threshold,
            save_path=save_path,
            load_path=load_path,
            seed=seed,
            use_cuda=use_cuda,
            identity_loss=identity_loss,
            uncertainty_weighting=uncertainty_weighting,
            log_vars_lr=log_vars_lr,
            class_aware_sampling=class_aware_sampling,
        )
        self.routing = routing

    def _load_base_model(self, name, tokenizer):
        model = super()._load_base_model(name, tokenizer)
        model.classifier = BranchHead(model.classifier, self.n_target_type)
        return model

    def _load_trained_model(self, tokenizer):
        model = super()._load_trained_model(tokenizer)
        # from_pretrained drops the saved BranchHead weights (it builds a Linear head):
        # load them into the new head; non-strict because log_vars is saved but not rebuilt
        model.load_state_dict(load_file(f"{self.load_path}/model.safetensors"), strict=False)
        return model

    def _loss_func(self):
        k = self.n_target_type

        def loss(outputs, labels, **_):
            logits, labels = outputs.logits.float(), labels.float()
            g = labels[:, :k].argmax(1)
            # Per row, the identity logits of the gold target type's head
            heads = logits[:, k:].unflatten(1, (k, -1))
            i = heads[torch.arange(len(g)), g]
            losses = torch.stack([
                F.cross_entropy(logits[:, :k], g),
                self._identity_loss_fn(i, labels[:, k:]),
            ])
            if not self.uncertainty_weighting:
                return losses.sum()
            s = self.log_vars_
            return (torch.exp(-s) * losses + s / 2).sum()

        return loss

    def predict_proba(self, X, target=None):
        """[P(g|x) (k) | P(i|x) (n)]; identities routed by `target` (gold one-hot) if given,
        else by the predicted target type (`routing`)."""
        k = self.n_target_type
        raw = super().predict_proba(X)  # [softmax t | sigmoid i_0 | ... ], via _proba
        p = raw[:, :k]
        if target is not None:
            w = np.asarray(target, dtype=float)
        elif self.routing == "hard":
            w = np.eye(k)[p.argmax(1)]
        else:
            w = p
        heads = raw[:, k:].reshape(len(raw), k, -1)
        return np.concatenate([p, np.einsum("ng,ngi->ni", w, heads)], axis=1)
