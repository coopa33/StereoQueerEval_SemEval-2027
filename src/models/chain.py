from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from globals import SEED
from models.multitask import MultiTaskBert


class ChainHead(nn.Module):
    """m classifier chains (Read et al., 2011) as heads on one encoder output h.

    Each chain is the target type (k logits, softmax) followed by the n identities in the
    chain's own order; identity link j sees h and the labels before it: the target type
    and the identities earlier in its order. Link logits: W h + (V * M) y, with M the
    chain's 0/1 mask of the labels each link may see. V starts at 0 (the chain starts
    as the plain multi-task head).

    The model's forward returns h unchanged; `train_logits` (gold y as the chain inputs,
    all links at once) and `decode` (predicted labels, link by link) run the chains.
    """

    def __init__(self, head: nn.Linear, k: int, n_chains: int, seed: int, order: list[int] | None = None):
        super().__init__()
        d, kn = head.in_features, head.out_features
        self.k, self.m = k, n_chains
        self.W = nn.Linear(d, n_chains * kn)
        self.V = nn.Parameter(torch.zeros(n_chains, kn - k, kn))
        # Identity order per chain (given, or random from the seed); a buffer, so it is saved with the model
        g = torch.Generator().manual_seed(seed)
        orders = [torch.tensor(order) if order else torch.randperm(kn - k, generator=g) for _ in range(n_chains)]
        self.register_buffer("orders", torch.stack(orders))
        self.to(head.weight.device, head.weight.dtype)

    def forward(self, h):
        return h

    def mask(self):
        """(m, n, k + n): identity link j sees the target type and the identities before it."""
        pos = self.orders.argsort(1)  # position of each identity in its chain
        before = (pos[:, None, :] < pos[:, :, None]).to(self.V.dtype)
        return torch.cat([torch.ones_like(before[..., : self.k]), before], dim=-1)

    def train_logits(self, h, y):
        """(B, m, k + n) logits of every link, with the gold labels y (B, k + n) as chain inputs."""
        z = self.W(h).view(len(h), self.m, -1)
        return torch.cat([z[..., : self.k], z[..., self.k :] + torch.einsum("bl,cjl->bcj", y, self.V * self.mask())], -1)

    @torch.no_grad()
    def decode(self, h, soft: bool, target=None):
        """(B, k + n) probabilities, mean over the chains. Each link gets the earlier links'
        decisions (0.5 / argmax), or their probabilities if `soft`; the target-type link is
        replaced by the gold one-hot `target` (B, k) if given."""
        k, z, vm = self.k, self.W(h).view(len(h), self.m, -1), self.V * self.mask()
        out = torch.zeros_like(z)
        for c in range(self.m):
            p_t = z[:, c, :k].softmax(-1)
            out[:, c, :k] = p_t
            y = torch.zeros_like(z[:, c])
            y[:, :k] = target if target is not None else p_t if soft else nn.functional.one_hot(p_t.argmax(1), k)
            for j in self.orders[c].tolist():
                p = torch.sigmoid(z[:, c, k + j] + y @ vm[c, j])
                out[:, c, k + j] = p
                y[:, k + j] = p if soft else (p >= 0.5).to(p.dtype)
        return out.mean(1)


class ChainBert(MultiTaskBert):
    """Shared encoder with classifier chains as heads (`ChainHead`); `n_chains` > 1 is an
    ensemble of classifier chains (ECC) with random identity orders (from the seed),
    probabilities averaged.

    Training: all links of all chains in one pass, with the gold labels as chain inputs
    (as Read et al.); the loss of `MultiTaskBert`, averaged over the chains. Prediction:
    link by link on the predicted labels. propagation: "hard" passes the earlier links'
    decisions (argmax target type, identities at 0.5; the output threshold is tuned
    separately), "soft" their probabilities.

    Link order (n_chains=1): the target type first, then the identities from the most to the
    least frequent in the training labels (ties: in IDENTITY_CLASSES order). With hard
    propagation a rare identity is almost never predicted at 0.5, so as an early link it
    would pass on almost always 0: little information, and unlike the gold labels in training.

    Learning rates: encoder and W at `learning_rate`, only the chain weights V at `head_lr`
    (our choice; not from a published implementation). Each entry of V is one scalar on a
    0/1 earlier label, starting at 0, so the most it can shift a logit is the most Adam can
    move it: about the learning rate per step. At the encoder's rate (~2e-5, a few hundred
    steps) that is ~0.01, and the chain would stay the plain multi-task head. W is not
    limited so: each logit sums over all dimensions of h, as in any fine-tuned head.
    """

    _output_name = "chain_bert"

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
        head_lr: float = 1e-3,
        training_epochs: int = 20,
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
        n_chains: int = 1,
        propagation: str = "hard",
        freeze_encoder: bool = False,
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
            freeze_encoder=freeze_encoder,
        )
        self.head_lr = head_lr
        self.n_chains = n_chains
        self.propagation = propagation

    def fit(self, X, y):
        counts = np.asarray(y)[:, self.n_target_type :].sum(0)
        self.order_ = np.argsort(-counts, kind="stable").tolist()  # most frequent identity first
        return super().fit(X, y)

    def _own_lr(self, model):
        return super()._own_lr(model) + [(model.classifier.V, self.head_lr)]

    def _load_base_model(self, name, tokenizer):
        model = super()._load_base_model(name, tokenizer)
        order = self.order_ if self.n_chains == 1 else None
        model.classifier = ChainHead(model.classifier, self.n_target_type, self.n_chains, self.seed, order)
        return model

    def _load_trained_model(self, tokenizer):
        model = super()._load_trained_model(tokenizer)
        # from_pretrained builds a Linear head and drops the saved chain heads: load them
        model.load_state_dict(load_file(f"{self.load_path}/model.safetensors"), strict=False)
        return model

    def _prepare_for_training(self, model):
        self.head_ = model.classifier  # for the loss, which only gets the model's outputs
        return super()._prepare_for_training(model)

    def _loss_func(self):
        base = super()._loss_func()

        def loss(outputs, labels, **kw):
            z = self.head_.train_logits(outputs.logits, labels.to(outputs.logits.dtype))
            return sum(base(SimpleNamespace(logits=z[:, c]), labels, **kw) for c in range(z.shape[1])) / z.shape[1]

        return loss

    def _proba(self, logits):
        return logits  # h: the chains run in predict_proba

    def predict_proba(self, X, target=None):
        """[P(target type) | P(identities)], mean over the chains; with the gold one-hot
        `target` (n, k) as the target-type link's decision if given."""
        h = torch.as_tensor(super().predict_proba(X), device=self.model_.device, dtype=self.model_.dtype)
        t = None if target is None else torch.as_tensor(np.asarray(target), device=h.device, dtype=h.dtype)
        return self.model_.classifier.decode(h, self.propagation == "soft", t).float().cpu().numpy()
