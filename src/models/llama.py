from typing import Any

import numpy as np
import torch.nn.functional as F
from peft import (
    LoraConfig,
    PeftConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from sklearn.utils.multiclass import check_classification_targets, unique_labels
from sklearn.utils.validation import check_is_fitted
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

from globals import SEED
from models.base import _HFClassifier

class Llama(_HFClassifier):
    """Llama decoder for text classification. The input and output strategy 
    are designed to be toggleable. The following options are available:

    - Either input only the text, or the text embedded within an instruction prompt.
    - Either a newly initialized scoring head, which MUST BE trained, or the pre-trained LM-head.

    To obtain predictions with the LM-head, the next-token logits of each label (e.g. "yes"/"no")
    are obtained at the last token hidden representation of the LM-Head. A softmax function is 
    applied to obtain prediction probabilities. 

    `prompt` should end with a cue like "Answer:". The labels may be unique strings tokens ("yes"/"no"), 
    or may be obtained from the mapping in the `verbalizer` attribute (e.g. yes_implicit / yes_explicit). 
    
    Inputs are left-padded so the last position is always a real token.

    Few-shot: with `n_shots` > 0, fit draws that many training rows per class (with `seed`),
    shuffles them and fills them into the prompt's `{examples}` placeholder as
    "Comment: <text>\nAnswer: <word>" blocks, in front of every comment it scores.

    Chat: with `chat=True` (instruct models, e.g. Qwen2.5 Instruct) the filled prompt is sent as
    one user turn of the tokenizer's chat template, and the head reads the answer word as the
    first token of the assistant's reply (without a leading space). The prompt then needs no
    "Answer:" cue (see prompts/*_chat.txt).

    `prompt`, `head`, `verbalizer` and `chat` are not saved with the adapter: pass the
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
        eval_batch_size: int = 8,  # as train_batch_size: memory grows with batch x length
        threshold: float = 0.5,
        prompt: str | None = None,
        head: str = "cls",  # "cls" (score head) or "lm" (yes/no next-token logits)
        verbalizer: dict[str, str] | None = None,  # head="lm": class -> answer word
        n_shots: int = 0,  # few-shot examples per class, drawn from the training rows
        chat: bool = False,  # prompt as a user turn of the chat template (instruct models)
        save_path: str | None = None,
        load_path: str | None = None,
        seed: int = SEED,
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
        self.n_shots = n_shots
        self.chat = chat
        self.save_path = save_path
        self.load_path = load_path
        self.seed = seed
        self.use_cuda = use_cuda

    def fit(self, X, y):
        if self.head == "lm" and np.ndim(y) == 2:
            raise ValueError('head="lm" does not support multi-label y; use head="cls".')
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(np.concatenate(
            [rng.choice(np.flatnonzero(y == c), self.n_shots, replace=False) for c in unique_labels(y)]
        ))
        words = self.verbalizer or {c: c for c in unique_labels(y)}
        self.examples_ = "".join(f"Comment: {X[i]}\nAnswer: {words[y[i]]}\n\n" for i in idx)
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
        """First token of each class word, as it follows the prompt: after "Answer:" with a
        leading space, at the start of the assistant's reply (chat) without."""
        words = self.verbalizer or {c: c for c in self.classes_}
        space = "" if self.chat else " "
        ids = [self.tokenizer_.encode(f"{space}{words[c]}", add_special_tokens=False)[0] for c in self.classes_]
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
        if self.load_path == self.model_type:  # zero-shot: the pretrained model as is
            return self._load_base_model(self.model_type, tokenizer)
        saved = PeftConfig.from_pretrained(self.load_path).task_type
        if (saved == TaskType.CAUSAL_LM) != (self.head == "lm"):
            raise ValueError(f"{self.load_path} holds a {saved} adapter, which does not match head={self.head!r}.")
        base = self._load_base_model(self.model_type, tokenizer)
        return PeftModel.from_pretrained(base, self.load_path)