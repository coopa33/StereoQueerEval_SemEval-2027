import numpy as np
import torch
from datasets import Dataset
from torch import nn
from transformers import AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput

from globals import SEED
from models.context import as_rows, context_loss, embed_contexts, enhance
from models.generative import GenerativeLlama
from models.llama import Llama

NO_CONTEXT = "(none)"  # stands in for an empty context in the prompt ("append") and the context pass ("concat")


class DecoderContextModel(nn.Module):
    """The LoRA model of `ContextLlama` with the inputs of "concat" and "embed":

    - "concat" (cls head): comment and context through the same decoder separately; the score
      head reads [last hidden state of the comment; of the context] (its input doubles).
    - "embed": a context vector (frozen sentence encoder), projected by `proj` to one token
      embedding, which replaces the embedding of the placeholder token in the prompt.

    Inputs are left-padded, so position -1 is the last real token of every row.
    """

    def __init__(self, model, mode: str, context_dim: int, context_token_id: int):
        super().__init__()
        self.model, self.mode, self.context_token_id = model, mode, context_token_id
        if mode == "embed":
            base = model.get_base_model()
            self.proj = nn.Linear(context_dim, base.config.hidden_size, device=base.device)

    @property
    def quantization_method(self):
        # The Trainer does not move a bitsandbytes model with .to(), which it does not support
        return getattr(self.model, "quantization_method", None)

    def _embed(self, input_ids, ctx_vec):
        emb = self.model.get_input_embeddings()(input_ids)
        ctx = self.proj(ctx_vec.to(self.proj.weight.dtype)).to(emb.dtype)[:, None]
        return torch.where((input_ids == self.context_token_id)[..., None], ctx, emb)

    def forward(self, input_ids, attention_mask, ctx_input_ids=None, ctx_attention_mask=None, ctx_vec=None, labels=None, **kwargs):
        if self.mode == "embed":
            return self.model(inputs_embeds=self._embed(input_ids, ctx_vec), attention_mask=attention_mask, labels=labels, **kwargs)
        m = self.model.get_base_model()  # LoRA layers in place; m.score is PEFT's trainable copy
        h = [
            m.model(input_ids=i, attention_mask=a, position_ids=(a.cumsum(-1) - 1).clamp(min=0)).last_hidden_state[:, -1]
            for i, a in ((input_ids, attention_mask), (ctx_input_ids, ctx_attention_mask))
        ]
        return SequenceClassifierOutput(logits=m.score(torch.cat(h, -1)))

    def generate(self, input_ids, attention_mask, ctx_vec, **kwargs):
        new = self.model.generate(inputs_embeds=self._embed(input_ids, ctx_vec), attention_mask=attention_mask, **kwargs)
        return torch.cat([input_ids, new], 1)  # as generate(input_ids=...): the prompt, then the new tokens

    def save_pretrained(self, path):
        self.model.save_pretrained(path)  # the adapter ("concat": with the new score head)
        if self.mode == "embed":
            torch.save(self.proj.state_dict(), f"{path}/context_proj.pt")


class ContextLlama(Llama):
    """Llama (LoRA, cls or LM head) fine-tuned on a comment and its context (a video's yt_title
    or yt_description), with the four context-injection methods of `ContextBert`, adapted to a
    decoder:

    - "append": the context in the prompt's `{context}` placeholder, before the comment.
      Without a prompt (cls head): "<context>\\n\\n<comment>".
    - "concat" (head="cls" only): comment and context through the decoder separately, the
      score head on both last hidden states (`DecoderContextModel`).
    - "embed": the context embedded by a frozen sentence encoder (`context_encoder`; an empty
      context is a zero vector), projected to one token embedding that replaces
      `context_token` in the prompt's `{context}` placeholder (default prompt as "append").
      `context_token` is a reserved special token of the tokenizer, used nowhere else.
    - "enhance": an LLM's rewrite of comment + context (`src/enhance_context.py`), read from
      `enhanced_file`, as the comment.

    X has two columns, [comment, context] (pipeline `--context`). max_seq_length caps the
    comment, max_context_length the context (None: the model's whole window, so in practice no
    truncation). An empty context is "(none)" in the prompt. Inputs are left-padded. No few-shot.
    """

    _output_name = "ctx_llama"

    def __init__(
        self,
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        learning_rate: float = 2e-4,
        training_epochs: int = 2,
        max_seq_length: int = 1024,
        max_context_length: int | None = None,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        eval_batch_size: int = 8,
        threshold: float = 0.5,
        prompt: str | None = None,
        head: str = "cls",
        verbalizer: dict[str, str] | None = None,
        chat: bool = False,
        save_path: str | None = None,
        load_path: str | None = None,
        seed: int = SEED,
        use_cuda: bool = False,
        context_mode: str = "append",  # "append" | "concat" | "embed" | "enhance"
        context_encoder: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # "embed" only
        context_token: str = "<|reserved_special_token_0|>",  # "embed" only; Qwen2.5: "<|box_start|>"
        enhanced_file: str | None = None,  # "enhance" only: TSV from src/enhance_context.py
    ):
        super().__init__(
            model_type=model_type,
            learning_rate=learning_rate,
            training_epochs=training_epochs,
            max_seq_length=max_seq_length,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            weight_decay=weight_decay,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            eval_batch_size=eval_batch_size,
            threshold=threshold,
            prompt=prompt,
            head=head,
            verbalizer=verbalizer,
            chat=chat,
            save_path=save_path,
            load_path=load_path,
            seed=seed,
            use_cuda=use_cuda,
        )
        self.max_context_length = max_context_length
        self.context_mode = context_mode
        self.context_encoder = context_encoder
        self.context_token = context_token
        self.enhanced_file = enhanced_file

    # === model ===

    def _load_tokenizer(self, name):
        tokenizer = super()._load_tokenizer(name)
        # Left padding in every mode: position -1 is the last real token, also where the cls head
        # cannot find the padding itself (inputs_embeds, "embed") and for the "concat" outputs
        tokenizer.padding_side = "left"
        self.context_token_id_ = tokenizer.convert_tokens_to_ids(self.context_token)
        return tokenizer

    def _load_base_model(self, name, tokenizer):
        model = super()._load_base_model(name, tokenizer)
        if self.context_mode == "concat":
            # The score head reads [comment; context]; initialised as the model initialises its own
            w = model.score.weight
            model.score = nn.Linear(2 * w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
            nn.init.normal_(model.score.weight, std=model.config.initializer_range)
        return model

    def _wrap(self, model):
        if self.context_mode not in ("concat", "embed"):
            return model
        dim = AutoConfig.from_pretrained(self.context_encoder).hidden_size
        return DecoderContextModel(model, self.context_mode, dim, self.context_token_id_)

    def _prepare_for_training(self, model):
        return self._wrap(super()._prepare_for_training(model))  # LoRA, then the wrapper

    def _load_trained_model(self, tokenizer):
        model = self._wrap(super()._load_trained_model(tokenizer))
        if self.context_mode == "embed":
            model.proj.load_state_dict(torch.load(f"{self.load_path}/context_proj.pt"))
        return model

    def _loss_func(self):
        if self.context_mode == "concat":
            return context_loss(self.multi_label_)
        return super()._loss_func()

    # === inputs ===

    def _cut(self, texts: list[str], max_length: int | None) -> list[str]:
        """Texts truncated to max_length tokens (None: the tokenizer's model_max_length)."""
        ids = self.tokenizer_(texts, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        return self.tokenizer_.batch_decode(ids, clean_up_tokenization_spaces=False)

    def _prompts(self, X) -> list[str]:
        """The filled prompt of every [comment, context] row (before the chat template)."""
        text, context = np.asarray(X).T.tolist()
        if self.context_mode == "enhance":
            text = enhance(text, context, self.enhanced_file)
        text = self._cut(text, self.max_seq_length)
        if self.context_mode == "embed":
            context = [self.context_token] * len(text)
        else:
            context = [c or NO_CONTEXT for c in self._cut(context, self.max_context_length)]
        prompt = self.prompt or ("{context}\n\n{text}" if self.context_mode in ("append", "embed") else "{text}")
        return [prompt.format(text=t, context=c, examples="") for t, c in zip(text, context)]

    def _context_columns(self, X) -> dict[str, list]:
        """The second input of "concat" (context tokens) and "embed" (context vectors)."""
        context = np.asarray(X)[:, 1].tolist()
        if self.context_mode == "concat":
            ctx = self.tokenizer_([c or NO_CONTEXT for c in context], truncation=True, max_length=self.max_context_length)
            return {"ctx_input_ids": ctx["input_ids"], "ctx_attention_mask": ctx["attention_mask"]}
        if self.context_mode == "embed":
            device = "cuda" if self._cuda() else "cpu"
            return {"ctx_vec": embed_contexts(context, self.context_encoder, self.max_context_length, self.eval_batch_size, device).tolist()}
        return {}

    def _to_ds(self, X, y=None):
        tok, prompts = self.tokenizer_, self._prompts(X)
        if self.chat:
            prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        data = dict(tok(prompts, add_special_tokens=not self.chat)) | self._context_columns(X)
        if y is not None:
            data["label"] = (y.astype(float) if self.multi_label_ else np.searchsorted(self.classes_, y)).tolist()
        return Dataset.from_dict(data)

    def _collate(self, features):
        features = as_rows(features)
        batch = super()._collate([{k: v for k, v in f.items() if not k.startswith("ctx_")} for f in features])
        batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # left padding
        if self.context_mode == "concat":
            ctx = self.tokenizer_.pad(
                [{"input_ids": f["ctx_input_ids"], "attention_mask": f["ctx_attention_mask"]} for f in features],
                return_tensors="pt",
            )
            batch["ctx_input_ids"], batch["ctx_attention_mask"] = ctx["input_ids"], ctx["attention_mask"]
        if self.context_mode == "embed":
            batch["ctx_vec"] = torch.tensor([f["ctx_vec"] for f in features])
        return batch


class ContextGenerativeLlama(GenerativeLlama, ContextLlama):
    """`GenerativeLlama` (subtask C) with `ContextLlama`'s context injection: "append", "embed"
    or "enhance" ("concat" needs a cls head). `prompt` (e.g. prompts/target_generative_context.txt)
    has `{context}` and `{text}`; "embed" generates from the input embeddings."""

    _output_name = "ctx_gen_llama"

    def __init__(
        self,
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        learning_rate: float = 2e-4,
        training_epochs: int = 2,
        max_seq_length: int = 1024,
        max_context_length: int | None = None,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        eval_batch_size: int = 8,
        threshold: float = 0.5,
        prompt: str | None = None,
        max_new_tokens: int = 24,
        save_path: str | None = None,
        load_path: str | None = None,
        seed: int = SEED,
        use_cuda: bool = False,
        context_mode: str = "append",  # "append" | "embed" | "enhance"
        context_encoder: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # "embed" only
        context_token: str = "<|reserved_special_token_0|>",  # "embed" only
        enhanced_file: str | None = None,  # "enhance" only: TSV from src/enhance_context.py
    ):
        super().__init__(
            model_type=model_type,
            learning_rate=learning_rate,
            training_epochs=training_epochs,
            max_seq_length=max_seq_length,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            weight_decay=weight_decay,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            eval_batch_size=eval_batch_size,
            threshold=threshold,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            save_path=save_path,
            load_path=load_path,
            seed=seed,
            use_cuda=use_cuda,
        )
        self.max_context_length = max_context_length
        self.context_mode = context_mode
        self.context_encoder = context_encoder
        self.context_token = context_token
        self.enhanced_file = enhanced_file

    def _prompt_ids(self, X) -> list[list[int]]:
        return self.tokenizer_([p + "\ntarget:" for p in self._prompts(X)])["input_ids"]

    def _to_ds(self, X, y):
        ds = super()._to_ds(X, y)
        for k, v in self._context_columns(X).items():
            ds = ds.add_column(k, v)
        return ds

    def _extra_inputs(self, X) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in self._context_columns(X).items()}

    def _collate(self, features):
        batch = super()._collate([{k: v for k, v in f.items() if k != "ctx_vec"} for f in features])
        if self.context_mode == "embed":
            batch["ctx_vec"] = torch.tensor([f["ctx_vec"] for f in features])
        return batch
