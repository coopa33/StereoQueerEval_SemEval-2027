from typing import Any
import faulthandler
import gc
import sys

import numpy as np
import torch
from datasets import Dataset
from peft import (
    LoraConfig,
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
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

import memdebug
from globals import SEED
from paths import P_OUT


class _HFClassifier(ClassifierMixin, BaseEstimator):
    """Shared sklearn wrapper around a Hugging Face sequence-classification model.

    Takes raw texts `X` and labels `y` (any labels, e.g. "yes"/"no").
    Subclasses define their own `__init__` (sklearn reads hyperparameters from
    its signature) and can override the hooks `_extra_load_kwargs`,
    `_prepare_for_training` and `_load_trained_model`.

    Every subclass `__init__` must set: model_type, learning_rate, training_epochs,
    max_seq_length, train_batch_size, gradient_accumulation_steps, weight_decay,
    eval_batch_size, threshold, save_path, load_path, use_cuda.
    """

    _output_name = "hf_cls"

    # Set by every subclass __init__ (declared here for type checkers)
    model_type: str
    learning_rate: float
    training_epochs: int
    max_seq_length: int
    train_batch_size: int
    gradient_accumulation_steps: int
    weight_decay: float
    eval_batch_size: int
    threshold: float
    save_path: str | None
    load_path: str | None
    use_cuda: bool

    # ------------------------------------------------------------------ hooks

    def _adjust_config(self, config) -> None:
        """Modify the model config in place before loading (e.g. quantization skips)."""

    def _extra_load_kwargs(self, config) -> dict[str, Any]:
        """Extra kwargs for `from_pretrained` (e.g. quantization)."""
        return {}

    def _prepare_for_training(self, model):
        """Modify the freshly loaded model before training (e.g. add LoRA)."""
        return model

    def _load_trained_model(self, tokenizer):
        """Load a model saved by `_train` from `load_path`."""
        return self._load_base_model(self.load_path, tokenizer)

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
        )
        self._adjust_config(config)
        model = AutoModelForSequenceClassification.from_pretrained(
            name,
            config=config,
            # Re-initialise the head if the checkpoint has one with another size
            ignore_mismatched_sizes=True,
            **self._extra_load_kwargs(config),
        )
        # Decoders need this to find the last non-pad token in each sequence
        model.config.pad_token_id = tokenizer.pad_token_id
        return model

    def _to_ds(self, X, y=None) -> Dataset:
        data: dict[str, list[Any]] = {"text": [str(x) for x in X]}
        if y is not None:
            data["label"] = [int(np.searchsorted(self.classes_, v)) for v in y]
        ds = Dataset.from_dict(data)
        # Use locals, not `self`: `map` pickles the function to fingerprint it,
        # and through `self` that would copy the whole model (self.model_) to RAM
        tokenizer, max_len = self.tokenizer_, self.max_seq_length
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=max_len),
            batched=True,
            remove_columns=["text"],
        )

    def _release(self):
        for attr in ("model_", "tokenizer_"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ fit

    def _train(self, X, y):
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

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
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
        self.classes_ = unique_labels(y)

        if self.load_path is not None:
            self._load()
        else:
            self._train(X, y)

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------ predict

    @torch.no_grad()
    def predict_proba(self, X):
        """Return class probabilities, shape (n_samples, n_classes), ordered as classes_."""
        check_is_fitted(self)
        self.model_.eval()
        device = next(self.model_.parameters()).device
        ds = self._to_ds(X)

        debug = memdebug.enabled()
        if debug:
            memdebug.log_memory("predict: start")
            # Also dump all stacks every 5 s from a C thread, in case whatever
            # uses the RAM holds the GIL and blocks the Python watcher thread
            faulthandler.dump_traceback_later(5, repeat=True, file=sys.stderr)

        probs = []
        try:
            for s in range(0, len(ds), self.eval_batch_size):
                batch = self.tokenizer_.pad(
                    ds[s : s + self.eval_batch_size], return_tensors="pt"
                )
                batch = {k: v.to(device) for k, v in batch.items()}
                if debug:
                    memdebug.log_memory(f"batch {s}: inputs on gpu")
                logits = self.model_(**batch).logits
                if debug:
                    if device.type == "cuda":
                        torch.cuda.synchronize()  # wait, so RAM is charged to the forward
                    memdebug.log_memory(
                        f"batch {s}: forward {tuple(batch['input_ids'].shape)}"
                    )
                probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        finally:
            if debug:
                faulthandler.cancel_dump_traceback_later()

        if debug:
            memdebug.log_memory("predict: end")
        return np.concatenate(probs, axis=0)

    def predict(self, X):
        proba = self.predict_proba(X)
        if len(self.classes_) == 2:
            idx = (proba[:, 1] >= self.threshold).astype(int)
        else:
            idx = proba.argmax(axis=1)
        return self.classes_[idx]

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_is_fitted") and self._is_fitted


class Llama(_HFClassifier):
    """Llama decoder with a sequence-classification head (LlamaForSequenceClassification).

    The hidden state of the last non-padding token is fed to a linear `score` head
    that outputs one logit per class. The backbone is fine-tuned with LoRA (or
    QLoRA with `load_in_4bit`, the default); the head is trained fully (PEFT `modules_to_save`,
    set automatically by TaskType.SEQ_CLS). `save_path` stores only the adapter
    and head; loading puts them back on top of `model_type`.
    """

    _output_name = "llama_cls"

    def __init__(
        self,
        # Llama 3.1 8B, pre-quantized to 4-bit (bitsandbytes NF4) by unsloth
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        learning_rate: float = 2e-4,
        training_epochs: int = 1,
        max_seq_length: int = 256,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        load_in_4bit: bool = True,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        eval_batch_size: int = 32,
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
        self.load_in_4bit = load_in_4bit
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.save_path = save_path
        self.load_path = load_path
        self.use_cuda = use_cuda

    # The classification head is created fresh and must stay a normal float layer
    _HEAD = "score"

    def _adjust_config(self, config) -> None:
        """Keep the `score` head out of a pre-quantized checkpoint's 4-bit layers.

        Pre-quantized checkpoints (e.g. unsloth/*-bnb-4bit) store their own list
        of modules to skip, made for the causal-LM head (`lm_head`). transformers
        uses that list as is, so without this the new `score` head would be
        created as a 4-bit layer and its initialisation fails ("normal_kernel_cuda"
        not implemented for 'Byte').
        """
        qc = getattr(config, "quantization_config", None)
        if qc is None:
            return
        qc = qc if isinstance(qc, dict) else qc.to_dict()
        skip = list(qc.get("llm_int8_skip_modules") or [])
        if self._HEAD not in skip:
            qc["llm_int8_skip_modules"] = skip + [self._HEAD]
        # unsloth checkpoints compute in bf16; on GPUs without bf16 (T4) use fp16
        if self._cuda():
            qc["bnb_4bit_compute_dtype"] = str(self._half_dtype()).removeprefix("torch.")
        config.quantization_config = qc

    def _extra_load_kwargs(self, config) -> dict[str, Any]:
        if not self.load_in_4bit:
            return {}
        if not self._cuda():
            raise ValueError(
                "load_in_4bit requires use_cuda=True and a CUDA device "
                "(pass load_in_4bit=False and a non-quantized model_type otherwise)."
            )
        if getattr(config, "quantization_config", None) is not None:
            # Already quantized: the checkpoint's settings (+ _adjust_config) are used
            return {"device_map": {"": 0}, "dtype": self._half_dtype()}
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int8_skip_modules=[self._HEAD],
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self._half_dtype(),
            ),
            "device_map": {"": 0},
            "dtype": self._half_dtype(),
        }

    def _prepare_for_training(self, model):
        if self.load_in_4bit:
            model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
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
