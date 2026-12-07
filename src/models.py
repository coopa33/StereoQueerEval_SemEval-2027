from collections.abc import Callable
from typing import Any
import gc

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import check_is_fitted
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from globals import SEED, TARGET_CLASSES
from paths import P_OUT


class _HFClassifier(ClassifierMixin, BaseEstimator):
    """Shared sklearn wrapper around a Hugging Face sequence-classification model.

    Takes raw texts `X` and labels `y`: either a 1D array of any labels (e.g.
    "yes"/"no"), or a 2D 0/1 indicator matrix for multi-label classification.
    Subclasses define their own `__init__` (sklearn reads hyperparameters from
    its signature) and can override the hooks `_load_kwargs`,
    `_prepare_for_training` and `_load_trained_model`.
    """

    _output_name = "hf_cls"

    # Every subclass __init__ must set these (declared here for type checkers)
    model_type: str
    learning_rate: float
    training_epochs: int
    max_seq_length: int
    train_batch_size: int
    gradient_accumulation_steps: int
    weight_decay: float
    eval_batch_size: int
    threshold: float
    prompt: str | None = None  # only Llama exposes it; Bert keeps None
    save_path: str | None
    load_path: str | None
    use_cuda: bool

    # ------------------------------------------------------------------ hooks

    def _load_kwargs(self, config) -> dict[str, Any]:
        """Extra kwargs for `from_pretrained`; may also adjust `config` in place."""
        return {}

    def _prepare_for_training(self, model):
        """Modify the freshly loaded model before training (e.g. add LoRA)."""
        return model

    def _load_trained_model(self, tokenizer):
        """Load a model saved by `_train` from `load_path`."""
        return self._load_base_model(self.load_path, tokenizer)

    def _auto_model(self):
        """The `AutoModel...` class to load the checkpoint with."""
        return AutoModelForSequenceClassification

    def _collate(self, features):
        """Pad a batch (list of examples or dict of lists); used for training and prediction."""
        return DataCollatorWithPadding(self.tokenizer_)(features)

    def _logits(self, outputs):
        """Class logits from the model outputs, shape (batch, n_classes)."""
        return outputs.logits

    def _loss_func(self) -> Callable | None:
        """Custom `Trainer` loss, or None for the model's own loss."""
        return None

    def _optimizer(self, trainer, model) -> torch.optim.Optimizer | None:
        """Custom optimizer (the Trainer's schedule still applies), or None for the Trainer's default."""
        return None

    def _proba(self, logits):
        """Probabilities from logits: per-label sigmoid if multi-label, else softmax."""
        return torch.sigmoid(logits) if self.multi_label_ else torch.softmax(logits, dim=-1)

    # ------------------------------------------------------------------ helpers

    def _cuda(self) -> bool:
        return self.use_cuda and torch.cuda.is_available()

    def _half_dtype(self) -> torch.dtype:
        """bf16 only if the GPU supports it in hardware (Ampere+), otherwise fp16.

        `torch.cuda.is_bf16_supported()` also returns True for software emulation
        (e.g. on a T4), which is many times slower than fp16 there.
        """
        if self._cuda() and torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
        return torch.float16

    def _load_tokenizer(self, name: str):
        tokenizer = AutoTokenizer.from_pretrained(name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return tokenizer

    def _load_base_model(self, name, tokenizer):
        config = AutoConfig.from_pretrained(
            name,
            num_labels=len(self.classes_),
            id2label={i: str(c) for i, c in enumerate(self.classes_)},
            label2id={str(c): i for i, c in enumerate(self.classes_)},
            # Multi-label: sigmoid + BCE loss instead of softmax + cross-entropy
            problem_type="multi_label_classification" if self.multi_label_ else None,
        )
        load_kwargs = self._load_kwargs(config)  # before from_pretrained: may edit config
        model = self._auto_model().from_pretrained(
            name,
            config=config,
            # Re-initialise the head if the checkpoint has one with another size (cls head)
            ignore_mismatched_sizes=True,
            **load_kwargs,
        )
        # Decoders need this to find the last non-pad token in each sequence (cls head)
        model.config.pad_token_id = tokenizer.pad_token_id
        return model

    def _to_ds(self, X, y=None) -> Dataset:
        data: dict[str, list[Any]] = {"text": [str(x) for x in X]}
        if y is not None:
            # BCE needs float targets; cross-entropy needs class indices
            data["label"] = (
                y.astype(float) if self.multi_label_ else np.searchsorted(self.classes_, y)
            ).tolist()
        ds = Dataset.from_dict(data)
        # Use locals, not `self`: `map` pickles the function to fingerprint it,
        # and through `self` that would copy the whole model (self.model_) to RAM
        tokenizer, max_len, prompt = self.tokenizer_, self.max_seq_length, self.prompt

        def encode(b):
            if prompt is None:
                return tokenizer(b["text"], truncation=True, max_length=max_len)
            # Truncate only the text, so the end of the prompt (read by the head) is kept;
            # max_len then counts the text only, the prompt's tokens come on top
            ids = tokenizer(b["text"], add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            texts = tokenizer.batch_decode(ids, clean_up_tokenization_spaces=False)
            return tokenizer([prompt.format(text=t) for t in texts])

        return ds.map(encode, batched=True, remove_columns=["text"])

    def _release(self):
        for attr in ("model_", "tokenizer_"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ fit

    def _train(self, X, y):
        # The new head and LoRA weights are initialised before the Trainer seeds anything
        set_seed(SEED)
        tokenizer = self._load_tokenizer(self.model_type)
        model = self._load_base_model(self.model_type, tokenizer)
        model = self._prepare_for_training(model)

        self.tokenizer_ = tokenizer
        ds = self._to_ds(X, y)

        cuda = self._cuda()
        bf16 = cuda and self._half_dtype() == torch.bfloat16
        args = TrainingArguments(
            output_dir=str(P_OUT / self._output_name),
            per_device_train_batch_size=self.train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            num_train_epochs=self.training_epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            warmup_steps=0.03,  # < 1 is interpreted as a fraction of total steps
            lr_scheduler_type="linear",
            bf16=bf16,
            fp16=cuda and not bf16,
            logging_steps=10,
            # Batch texts of similar length together: much less padding
            train_sampling_strategy="group_by_length",
            save_strategy="no",
            report_to="none",
            seed=SEED,
            use_cpu=not cuda,
        )

        loss_func = self._loss_func()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            processing_class=tokenizer,
            data_collator=self._collate,
            compute_loss_func=loss_func,
        )
        if loss_func is not None:
            # A custom loss is assumed to be scaled for gradient accumulation already; ours is a per-batch mean
            trainer.loss_is_scaled_for_ga = False
        # Set before train(): the Trainer then builds only its learning-rate schedule around it
        trainer.optimizer = self._optimizer(trainer, model)
        trainer.train()

        self.model_ = model
        if self.save_path is not None:
            model.save_pretrained(self.save_path)
            tokenizer.save_pretrained(self.save_path)

    def _load(self):
        assert self.load_path is not None
        self.tokenizer_ = self._load_tokenizer(self.load_path)
        self.model_ = self._load_trained_model(self.tokenizer_)
        if self._cuda() and next(self.model_.parameters()).device.type == "cpu":
            self.model_.to("cuda")

    def fit(self, X, y):
        self._release()
        check_classification_targets(y)
        self.multi_label_ = np.ndim(y) == 2
        self.classes_ = unique_labels(y)  # multi-label: column indices 0..n-1

        if self.load_path is not None:
            self._load()
        else:
            self._train(X, y)
        return self

    # ------------------------------------------------------------------ predict

    @torch.no_grad()
    def predict_proba(self, X):
        """Class probabilities (per-label sigmoid if multi-label), shape (n_samples, n_classes)."""
        check_is_fitted(self)
        self.model_.eval()
        device = next(self.model_.parameters()).device
        ds = self._to_ds(X)

        probs = []
        for s in range(0, len(ds), self.eval_batch_size):
            # BatchEncoding.to moves the tensors and leaves non-tensors (logits_to_keep) as is
            batch = BatchEncoding(self._collate(ds[s : s + self.eval_batch_size])).to(device)
            logits = self._logits(self.model_(**batch)).float()
            probs.append(self._proba(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.multi_label_:
            return (proba >= self.threshold).astype(int)
        if len(self.classes_) == 2:
            idx = (proba[:, 1] >= self.threshold).astype(int)
        else:
            idx = proba.argmax(axis=1)
        return self.classes_[idx]


class Llama(_HFClassifier):
    """Llama decoder with a sequence-classification head (LlamaForSequenceClassification).

    The hidden state of the last non-padding token is fed to a linear `score` head
    that outputs one logit per class. The backbone is fine-tuned with LoRA; with a
    pre-quantized checkpoint (the default) that is QLoRA, in 4-bit on the GPU. The
    head is trained fully (PEFT `modules_to_save`,
    set automatically by TaskType.SEQ_CLS). `save_path` stores only the adapter
    and head; loading puts them back on top of `model_type`.

    With `head="lm"` the pretrained LM head is used instead: the class
    probabilities are the softmax over the next-token logits, at the last
    position, of the first token of each class word (e.g. " no" / " yes"), so
    `prompt` should end with a cue like "Answer:". The class words are the class
    names, or `verbalizer` (class -> word) for names that are not natural answers
    or share a first token (e.g. yes_implicit / yes_explicit). Training uses cross-entropy
    on those logits. Inputs are left-padded so the last position is always a
    real token.

    `prompt`, `head` and `verbalizer` are not saved with the adapter: pass the
    same values with `load_path` as for training (a wrong `head` raises an error).
    """

    _output_name = "llama_cls"

    def __init__(
        self,
        # Llama 3.1 8B, pre-quantized to 4-bit (bitsandbytes NF4) by unsloth
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        learning_rate: float = 2e-4,
        training_epochs: int = 1,
        max_seq_length: int = 1024,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        eval_batch_size: int = 32,
        threshold: float = 0.5,
        prompt: str | None = None,
        head: str = "cls",  # "cls" (score head) or "lm" (yes/no next-token logits)
        verbalizer: dict[str, str] | None = None,  # head="lm": class -> answer word
        save_path: str | None = None,
        load_path: str | None = None,
        use_cuda: bool = False,
    ):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.training_epochs = training_epochs
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.weight_decay = weight_decay
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.prompt = prompt
        self.head = head
        self.verbalizer = verbalizer
        self.save_path = save_path
        self.load_path = load_path
        self.use_cuda = use_cuda

    def fit(self, X, y):
        if self.head == "lm" and np.ndim(y) == 2:
            raise ValueError('head="lm" does not support multi-label y; use head="cls".')
        return super().fit(X, y)

    def _auto_model(self):
        return AutoModelForCausalLM if self.head == "lm" else AutoModelForSequenceClassification

    def _load_tokenizer(self, name: str):
        tokenizer = super()._load_tokenizer(name)
        if self.head == "lm":
            # With logits_to_keep=1 only the last position is computed: it must not be a pad
            tokenizer.padding_side = "left"
        return tokenizer

    def _collate(self, features):
        batch = super()._collate(features)
        if self.head == "lm":
            # Number positions from each text's first real token, as generate() does with left
            # padding: RoPE is shift-invariant in theory, but this keeps half-precision results
            # independent of the padding
            batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            # A forward() argument, not data: the Trainer only passes the batch to the model
            batch["logits_to_keep"] = 1
        return batch

    def _label_token_ids(self) -> list[int]:
        """First token of each class word, as it follows the prompt (with a leading space)."""
        words = self.verbalizer or {c: c for c in self.classes_}
        ids = [self.tokenizer_.encode(f" {words[c]}", add_special_tokens=False)[0] for c in self.classes_]
        if len(set(ids)) < len(ids):
            # e.g. yes_implicit / yes_explicit, or the 0/1 labels a VotingClassifier passes on
            raise ValueError(f"Class words {[str(words[c]) for c in self.classes_]} share a first token; pass a verbalizer.")
        return ids

    def _logits(self, outputs):
        if self.head == "cls":
            return outputs.logits
        return outputs.logits[:, -1, self._label_token_ids()]

    def _loss_func(self):
        if self.head == "cls":
            return None
        # Cross-entropy over the label-word logits; ignores the Trainer's extra kwargs (num_items_in_batch)
        return lambda outputs, labels, **_: F.cross_entropy(self._logits(outputs).float(), labels)

    def _load_kwargs(self, config) -> dict[str, Any]:
        """Pre-quantized checkpoints (e.g. unsloth/*-bnb-4bit) load in 4-bit on the GPU."""
        # No generation, so no KV cache: in eval mode it would cost ~5 GB per prediction batch
        config.use_cache = False
        qc = getattr(config, "quantization_config", None)
        if not qc:
            return {}  # normal checkpoint: load as usual
        if not self._cuda():
            raise ValueError(f"{self.model_type} is 4-bit and needs use_cuda=True and a GPU.")
        # The checkpoint only keeps "lm_head" unquantized; the new classification head
        # ("score", cls head only) must stay a normal layer too, or its initialisation crashes
        qc["llm_int8_skip_modules"] = [*(qc.get("llm_int8_skip_modules") or []), "score"]
        # unsloth assumes bf16; use fp16 on GPUs without real bf16 support (e.g. T4)
        qc["bnb_4bit_compute_dtype"] = str(self._half_dtype()).removeprefix("torch.")
        return {"device_map": {"": 0}, "dtype": self._half_dtype()}

    def _prepare_for_training(self, model):
        if getattr(model.config, "quantization_config", None):
            model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM if self.head == "lm" else TaskType.SEQ_CLS,
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        return get_peft_model(model, lora_config)

    def _load_trained_model(self, tokenizer):
        """Load the base model, then the saved LoRA adapter (+ head) on top."""
        assert self.load_path is not None
        saved = PeftConfig.from_pretrained(self.load_path).task_type
        if (saved == TaskType.CAUSAL_LM) != (self.head == "lm"):
            raise ValueError(f"{self.load_path} holds a {saved} adapter, which does not match head={self.head!r}.")
        base = self._load_base_model(self.model_type, tokenizer)
        return PeftModel.from_pretrained(base, self.load_path)


class Bert(_HFClassifier):
    """Encoder (BERT-style) with a sequence-classification head.

    The whole model is fine-tuned (no LoRA). `save_path` stores the full model,
    and `load_path` loads it back as is. Works with any encoder checkpoint that
    `AutoModelForSequenceClassification` supports (BERT, RoBERTa, XLM-R, ...).
    """

    _output_name = "bert_cls"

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
    ):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.training_epochs = training_epochs
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.weight_decay = weight_decay
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.save_path = save_path
        self.load_path = load_path
        self.use_cuda = use_cuda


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

    # Distribution-balanced loss, Huang et al. (2021) Reuters settings
    DB_ALPHA, DB_BETA, DB_MU = 0.1, 10.0, 0.9  # smoothing of the re-balanced weight: alpha + sigmoid(beta * (r - mu))
    DB_KAPPA, DB_LAMBDA = 0.05, 2.0  # negative-tolerant regularization: class-bias scale, negative-logit scale
    DB_FOCAL_GAMMA, DB_FOCAL_ALPHA = 2.0, 0.5  # focal term ("db"); alpha_t = 0.5 for positives and negatives
    DB_NOFOCAL_WEIGHT = 0.5  # loss_weight of "db_nofocal" in their train.py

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
        if self.identity_loss == "bce":
            return F.binary_cross_entropy_with_logits(logits, labels)

        # An identity without training examples counts as 1: the loss is undefined for 0 (NaN for every example)
        freq = torch.as_tensor(self.identity_freq_, dtype=torch.float32, device=logits.device).clamp(min=1)
        # Re-balanced weight: (1/n_i) / sum of 1/n_j over the identities of the example, smoothed
        freq_inv = 1 / freq
        r = freq_inv / (labels * freq_inv).sum(1, keepdim=True)
        weight = torch.sigmoid(self.DB_BETA * (r - self.DB_MU)) + self.DB_ALPHA
        # Negative-tolerant regularization: class-specific bias, then negatives' logits * lambda, weight / lambda
        logits = logits - self.DB_KAPPA * torch.log(self.train_num_ / freq - 1)
        logits = logits * (1 - labels) * self.DB_LAMBDA + logits * labels
        weight = weight / self.DB_LAMBDA * (1 - labels) + weight * labels

        if self.identity_loss == "db_nofocal":
            return self.DB_NOFOCAL_WEIGHT * F.binary_cross_entropy_with_logits(logits, labels, weight=weight)
        pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, labels, reduction="none"))
        alpha_t = torch.where(labels == 1, self.DB_FOCAL_ALPHA, 1 - self.DB_FOCAL_ALPHA)
        bce = F.binary_cross_entropy_with_logits(logits, labels, weight=weight, reduction="none")
        return (alpha_t * (1 - pt) ** self.DB_FOCAL_GAMMA * bce).mean()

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


class MultiTaskLlama(_MultiTask, Llama):
    _output_name = "mt_llama"
