import math
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from globals import SEED
from models.multitask import MultiTaskBert


class ConditionedHead(nn.Module):
    """Target-type head plus one identity head conditioned on a target-type vector c (k),
    replacing the model's Linear(d, k + n) classification head.

    "concat": identity = W [h; c]. "film": h' = gamma(c) * h + beta(c), identity = W h',
    with gamma = 1 + Linear(c) and beta = Linear(c) zero-initialised (identity transform),
    trained at its own learning rate (`ConditionedBert.film_lr`).
    Labels do not reach the model's forward, so the identity logits come for every c at once:
    [t (k) | i(onehot 0) (n) | ... | i(onehot k-1) (n) | i(P(g)) (n)]; the loss and
    predict_proba pick one. P(g) is not detached, so the identity loss also trains the target head.
    """

    def __init__(self, head: nn.Linear, k: int, conditioning: str):
        super().__init__()
        d, n = head.in_features, head.out_features - k
        self.k, self.conditioning = k, conditioning
        self.target = nn.Linear(d, k)
        if conditioning == "film":
            self.film = nn.Linear(k, 2 * d)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            self.identity = nn.Linear(d, n)
        else:
            self.identity = nn.Linear(d + k, n)
        self.to(head.weight.device, head.weight.dtype)

    def condition(self, h, c):
        """Identity logits of h given the target-type vector c."""
        if self.conditioning == "film":
            gamma, beta = self.film(c).chunk(2, dim=-1)
            return self.identity((1 + gamma) * h + beta)
        return self.identity(torch.cat([h, c], dim=-1))

    def forward(self, h):
        t = self.target(h)
        eye = torch.eye(self.k, device=h.device, dtype=h.dtype)
        cs = [eye[j].expand_as(t) for j in range(self.k)] + [t.softmax(-1)]
        return torch.cat([t] + [self.condition(h, c) for c in cs], dim=-1)


class ConditionedBert(MultiTaskBert):
    """MultiTaskBert with one identity head conditioned on the target type g (`ConditionedHead`).

    conditioning: "concat" | "film". teacher_forcing: fraction of the optimizer steps
    (counted as micro-batches // gradient_accumulation_steps, out of the Trainer's
    max_steps) in which the identity head gets the gold one-hot g; afterwards, and at
    inference, it gets the predicted P(g), so it sees noisy g before test time.
    film_lr: learning rate of the zero-initialised FiLM layer (no weight decay). At the encoder's
    rate (2e-5) gamma and beta move by at most ~0.01 in a run, so FiLM would stay the identity.
    """

    _output_name = "cond_bert"

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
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
        conditioning: str = "concat",
        teacher_forcing: float = 0.5,
        film_lr: float = 1e-3,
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
            seed=seed,
            use_cuda=use_cuda,
            identity_loss=identity_loss,
            uncertainty_weighting=uncertainty_weighting,
            log_vars_lr=log_vars_lr,
            class_aware_sampling=class_aware_sampling,
        )
        self.conditioning = conditioning
        self.teacher_forcing = teacher_forcing
        self.film_lr = film_lr

    def _load_base_model(self, name, tokenizer):
        model = super()._load_base_model(name, tokenizer)
        model.classifier = ConditionedHead(model.classifier, self.n_target_type, self.conditioning)
        return model

    def _own_lr(self, model):
        own = super()._own_lr(model)
        if self.conditioning == "film":
            own += [(p, self.film_lr) for p in model.classifier.film.parameters()]
        return own

    def _load_trained_model(self, tokenizer):
        model = super()._load_trained_model(tokenizer)
        # As MultiTaskBert with stack_prop: from_pretrained drops the saved head weights
        model.load_state_dict(load_file(f"{self.load_path}/model.safetensors"), strict=False)
        return model

    def _loss_func(self):
        k, n = self.n_target_type, len(self.classes_) - self.n_target_type
        # Teacher forcing for the first fraction of the training micro-batches (loss calls)
        forced = self.teacher_forcing * self.training_epochs * math.ceil(self.train_num_ / self.train_batch_size)
        base = super()._loss_func()
        calls = 0

        def loss(outputs, labels, **kw):
            nonlocal calls
            logits = outputs.logits
            i = logits[:, k:].view(len(logits), k + 1, n)
            g = labels[:, :k].argmax(1)  # gold one-hot conditioning during teacher forcing
            if calls >= forced:
                g = torch.full_like(g, k)  # then P(g)
            calls += 1
            return base(SimpleNamespace(logits=torch.cat([logits[:, :k], i[torch.arange(len(i), device=g.device), g]], 1)), labels, **kw)

        return loss

    def predict_proba(self, X, target=None):
        """[P(g) | identity probabilities given P(g)], or given the gold one-hot `target` (n, k)."""
        k = self.n_target_type
        p = super().predict_proba(X)  # sigmoid of every conditioned version
        i = p[:, k:].reshape(len(p), k + 1, -1)
        g = np.full(len(p), k) if target is None else np.asarray(target).argmax(1)
        return np.concatenate([p[:, :k], i[np.arange(len(p)), g]], axis=1)
