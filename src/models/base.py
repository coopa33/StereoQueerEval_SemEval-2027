from collections.abc import Callable
from typing import Any
import gc

import numpy as np
import torch
from datasets import Dataset

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import check_is_fitted
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    PrinterCallback,
    ProgressCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers import logging as hf_logging

from paths import P_OUT


class _OneLineProgress(ProgressCallback):
    """Progress bar that shows the latest loss on the bar instead of printing a line per log."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.training_bar is not None and "loss" in logs:
            self.training_bar.set_postfix(loss=f"{logs['loss']:.4f}")


class _HFClassifier(ClassifierMixin, BaseEstimator):
    """Shared sklearn wrapper around a Hugging Face sequence-classification model.

    Takes raw texts `X` and labels `y`: either a 1D array of any labels (e.g.
    "yes"/"no"), or a 2D 0/1 indicator matrix for multi-label classification.
    Subclasses define their own `__init__` (sklearn reads hyperparameters from
    its signature) and can override the hooks `_load_kwargs`,
    `_prepare_for_training` and `_load_trained_model`.
    """

    _output_name = "hf_cls"
    _warmup = 0.03  # fraction of steps with linear warmup (QLoRA's default; encoders: Bert._warmup)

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
    examples_: str = ""  # few-shot examples for the prompt's {examples}; set by Llama.fit
    chat: bool = False  # wrap the filled prompt in the tokenizer's chat template (Llama's `chat`)
    save_path: str | None
    load_path: str | None
    seed: int
    use_cuda: bool

    # === hooks ===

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

    def _own_lr(self, model) -> list[tuple[torch.nn.Parameter, float]]:
        """Parameters trained at their own learning rate (and without weight decay)."""
        return []

    def _optimizer(self, trainer, model) -> torch.optim.Optimizer | None:
        """The Trainer's default AdamW (decay / no-decay groups), plus the `_own_lr` parameters
        at their own rate; None (the Trainer's default) if there are none. The Trainer's
        learning-rate schedule scales every group."""
        own = self._own_lr(model)
        if not own:
            return None
        decay = set(trainer.get_decay_parameter_names(model))
        skip = {id(p) for p, _ in own}
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in skip]
        return torch.optim.AdamW(
            [
                {"params": [p for n, p in params if n in decay], "weight_decay": self.weight_decay},
                {"params": [p for n, p in params if n not in decay], "weight_decay": 0.0},
            ]
            + [{"params": [p], "lr": lr, "weight_decay": 0.0} for p, lr in own],
            lr=self.learning_rate,
        )

    def _proba(self, logits):
        """Probabilities from logits: per-label sigmoid if multi-label, else softmax."""
        return torch.sigmoid(logits) if self.multi_label_ else torch.softmax(logits, dim=-1)

    def _train_sampler(self, y) -> torch.utils.data.Sampler | None:
        """Custom training sampler, or None for the Trainer's (length-grouped) one."""
        return None


    # === helpers ===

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
        tokenizer, max_len, prompt, examples, chat = self.tokenizer_, self.max_seq_length, self.prompt, self.examples_, self.chat

        def encode(b):
            if prompt is None:
                return tokenizer(b["text"], truncation=True, max_length=max_len)
            # Truncate only the text, so the end of the prompt (read by the head) is kept;
            # max_len then counts the text only, the prompt's tokens come on top
            ids = tokenizer(b["text"], add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            texts = tokenizer.batch_decode(ids, clean_up_tokenization_spaces=False)
            prompts = [prompt.format(text=t, examples=examples) for t in texts]
            if chat:
                # One user turn, then the assistant cue: the head reads the first token of the answer
                prompts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
            # The chat template already holds the special tokens
            return tokenizer(prompts, add_special_tokens=not chat)

        return ds.map(encode, batched=True, remove_columns=["text"])

    def _release(self):
        for attr in ("model_", "tokenizer_"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # === fit ===

    def _train(self, X, y):
        # The new head and LoRA weights are initialised before the Trainer seeds anything
        set_seed(self.seed)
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
            warmup_steps=self._warmup,  # < 1 is interpreted as a fraction of total steps
            lr_scheduler_type="linear",
            bf16=bf16,
            fp16=cuda and not bf16,
            logging_steps=10,
            # Batch texts of similar length together: much less padding
            train_sampling_strategy="group_by_length",
            save_strategy="no",
            report_to="none",
            seed=self.seed,
            use_cpu=not cuda,
        )

        # Trainer adjustments
        loss_func = self._loss_func()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            processing_class=tokenizer,
            data_collator=self._collate,
            compute_loss_func=loss_func,
        )
        sampler = self._train_sampler(y)
        if sampler is not None:
            trainer._get_train_sampler = lambda *_: sampler
        if loss_func is not None:
            # A custom loss is assumed to be scaled for gradient accumulation already; ours is a per-batch mean
            trainer.loss_is_scaled_for_ga = False
        if hf_logging.get_verbosity() >= hf_logging.ERROR:
            # Quiet runs (TRANSFORMERS_VERBOSITY=error): one progress line with the loss, no log lines
            trainer.remove_callback(PrinterCallback)
            trainer.remove_callback(ProgressCallback)
            trainer.add_callback(_OneLineProgress)

        # Set before train(), so the Trainer builds only its learning-rate schedule around it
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

    # === predict ===

    @torch.no_grad()
    def predict_proba(self, X):
        """Class probabilities (per-label sigmoid if multi-label), shape (n_samples, n_classes)."""
        check_is_fitted(self)
        self.model_.eval()
        device = next(self.model_.parameters()).device
        ds = self._to_ds(X)
        # Longest texts first: batches of similar length need little padding, and the
        # memory peak comes in the first batch instead of whenever a long text turns up
        order = np.argsort([-len(ids) for ids in ds["input_ids"]], kind="stable")
        ds = ds.select(order)

        probs = []
        for s in range(0, len(ds), self.eval_batch_size):
            # BatchEncoding.to moves the tensors and leaves non-tensors (logits_to_keep) as is
            batch = BatchEncoding(self._collate(ds[s : s + self.eval_batch_size])).to(device)
            # Same mixed precision as the Trainer uses in training; without it the fp32 embeddings
            # (k-bit preparation) keep every activation in fp32, about twice the memory
            with torch.autocast("cuda", dtype=self._half_dtype(), enabled=self._cuda()):
                logits = self._logits(self.model_(**batch)).float()
            probs.append(self._proba(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)[np.argsort(order)]  # back to the input order

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.multi_label_:
            return (proba >= self.threshold).astype(int)
        if len(self.classes_) == 2:
            idx = (proba[:, 1] >= self.threshold).astype(int)
        else:
            idx = proba.argmax(axis=1)
        return self.classes_[idx]
