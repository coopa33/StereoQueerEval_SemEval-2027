from typing import Any, Tuple
import gc

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, _fit_context
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import check_is_fitted
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from globals import SEED
from paths import P_OUT


class Llama(ClassifierMixin, BaseEstimator):
    """Llama decoder with a sequence-classification head (LlamaForSequenceClassification).

    The hidden state of the last non-padding token is fed to a linear `score` head
    that outputs one logit per class. The backbone is fine-tuned with LoRA; the head
    is trained fully (PEFT `modules_to_save`, set automatically by TaskType.SEQ_CLS).
    """

    def __init__(
        self,
        model_type: str = "unsloth/Llama-3.2-1B",
        learning_rate: float = 2e-4,
        training_epochs: int = 1,
        max_seq_length: int = 256,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        load_in_4bit: bool = False,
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

    # ------------------------------------------------------------------ helpers

    def _cuda(self) -> bool:
        return self.use_cuda and torch.cuda.is_available()

    def _load_tokenizer(self, name: str):
        tokenizer = AutoTokenizer.from_pretrained(name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # LlamaForSequenceClassification locates the last non-pad token per row,
        # so right padding (HF default for classification) is fine.
        tokenizer.padding_side = "right"
        return tokenizer

    def _load_base_model(self, tokenizer):
        kwargs: dict[str, Any] = dict(
            num_labels=len(self.classes_),
            id2label={i: str(c) for i, c in enumerate(self.classes_)},
            label2id={str(c): i for i, c in enumerate(self.classes_)},
            # Re-initialise the head if the checkpoint has one with another size
            ignore_mismatched_sizes=True,
        )
        if self.load_in_4bit:
            if not self._cuda():
                raise ValueError(
                    "load_in_4bit requires use_cuda=True and a CUDA device."
                )
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=(
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                ),
            )
            kwargs["device_map"] = {"": 0}

        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_type, **kwargs
        )
        # Needed so the model can find the last non-pad token in each sequence
        model.config.pad_token_id = tokenizer.pad_token_id
        return model

    def _to_ds(self, X, y=None) -> Dataset:
        data: dict[str, list[Any]] = {"text": [str(x) for x in X]}
        if y is not None:
            data["label"] = [int(np.searchsorted(self.classes_, v)) for v in y]
        ds = Dataset.from_dict(data)
        return ds.map(
            lambda b: self.tokenizer_(
                b["text"], truncation=True, max_length=self.max_seq_length
            ),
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
        model = self._load_base_model(tokenizer)

        if self.load_in_4bit:
            model = prepare_model_for_kbit_training(model)

        # (Q)LoRA on the decoder; TaskType.SEQ_CLS keeps the `score` head trainable.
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
        model = get_peft_model(model, lora_config)

        self.tokenizer_ = tokenizer
        ds = self._to_ds(X, y)

        cuda = self._cuda()
        bf16 = cuda and torch.cuda.is_bf16_supported()
        args = TrainingArguments(
            output_dir=str(P_OUT / "llama_cls"),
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
        """Load a LoRA adapter (+ score head) saved by `_train` on top of `model_type`."""
        assert self.load_path is not None
        tokenizer = self._load_tokenizer(self.load_path)
        base = self._load_base_model(tokenizer)
        self.model_ = PeftModel.from_pretrained(base, self.load_path)
        self.tokenizer_ = tokenizer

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

        probs = []
        for s in range(0, len(ds), self.eval_batch_size):
            batch = self.tokenizer_.pad(
                ds[s : s + self.eval_batch_size], return_tensors="pt"
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = self.model_(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())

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


class Bert(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 0.001,
        solver: str = "AdamW",
        training_epochs: int = 1,
        max_seq_length: int = 128,
        train_batch_size: int = 8,
        use_early_stopping: bool = False,
        weight_decay: float = 0.0,
        load_path: str | None = None,
        use_cuda: bool = False,
        class_weights: Tuple[float, float] = (1.0, 1.0),
    ):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.solver = solver
        self.training_epochs = training_epochs
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.use_early_stopping = use_early_stopping
        self.weight_decay = weight_decay
        self.load_path = load_path
        self.use_cuda = use_cuda
        self.class_weights = class_weights

    def _df_to_list(self, df):
        return [row["text"] for _, row in df.iterrows()]

    @_fit_context(prefer_skip_nested_validation=True)
    def _train(self, X, y):

        # The simpletransformer model is instantiated here with
        # the constructor parameters. Any configuration options
        # not specified in the constructor are set to the
        # simpletransfomer defaults.
        args = ClassificationArgs()
        args.learning_rate = self.learning_rate
        args.optimizer = self.solver
        args.num_train_epochs = self.training_epochs
        args.max_seq_length = self.max_seq_length
        args.train_batch_size = self.train_batch_size
        args.use_early_stopping = self.use_early_stopping
        args.weight_decay = self.weight_decay

        # The model is saved for prediction
        self.model_ = ClassificationModel(
            "bert",
            self.model_type,
            weight=[self.class_weights[0], self.class_weights[1]],
            args=args,
            use_cuda=self.use_cuda,
        )

        df = pd.DataFrame({"text": X, "labels": y})
        self.model_.train_model(df)

    def _load(self, X, y):

        self.model_ = ClassificationModel(
            "bert", self.load_path, use_cuda=self.use_cuda
        )

    def fit(self, X, y):

        check_classification_targets(y)
        self.classes_ = unique_labels(y)

        if self.load_path is not None:
            self._load(X, y)
        else:
            self._train(X, y)

        self._is_fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        texts = list(X)
        preds, _ = self.model_.predict(texts)
        return preds

    def predict_proba(self, X):
        check_is_fitted(self)
        texts = list(X)
        _, model_outputs = self.model_.predict(texts)
        return softmax(model_outputs, axis=1)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_is_fitted") and self._is_fitted
