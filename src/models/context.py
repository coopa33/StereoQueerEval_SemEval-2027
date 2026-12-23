import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput

from globals import SEED
from models.bert import Bert
from models.chain import ChainBert


def enhance(text: list[str], context: list[str], enhanced_file: str) -> list[str]:
    """The LLM rewrite of every (comment, context) pair, from a TSV of src/enhance_context.py."""
    table = pd.read_csv(enhanced_file, sep="\t", keep_default_na=False)
    enhanced = dict(zip(zip(table["text"], table["context"]), table["enhanced"]))
    return [enhanced[t, c] for t, c in zip(text, context)]


@torch.no_grad()
def embed_contexts(context: list[str], encoder_name: str, max_length: int | None, batch_size: int, device: str) -> np.ndarray:
    """Sentence embeddings of the contexts (each distinct one once; mean pooling, normalised);
    "" -> zero vector. max_length None: the encoder's own limit."""
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name).to(device).eval()
    unique = sorted(set(context) - {""})
    vecs = {"": torch.zeros(encoder.config.hidden_size)}
    for s in range(0, len(unique), batch_size):
        texts = unique[s : s + batch_size]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(encoder.device)
        mask = batch["attention_mask"][..., None]
        mean = (encoder(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
        vecs.update(zip(texts, F.normalize(mean, dim=-1).cpu()))
    return torch.stack([vecs[c] for c in context]).numpy()


def context_loss(multi_label: bool):
    """Trainer loss on the logits of a context wrapper (which computes no loss itself)."""
    if multi_label:
        return lambda outputs, labels, **_: F.binary_cross_entropy_with_logits(outputs.logits.float(), labels.float())
    return lambda outputs, labels, **_: F.cross_entropy(outputs.logits.float(), labels)


def as_rows(features):
    """A slice ds[a:b] in prediction (dict of lists) -> list of rows, as the Trainer passes them."""
    if isinstance(features, dict):
        return [dict(zip(features, row)) for row in zip(*features.values())]
    return features


class ContextModel(nn.Module):
    """Sequence-classification encoder that also reads a context, for the "concat" and "embed"
    modes of `ContextBert`:

    - "concat": comment and context through the same encoder separately; the head reads
      [pooled comment; pooled context] (its input doubles, so it is replaced).
    - "embed": a context vector (frozen sentence encoder), projected to a token embedding
      and inserted after [CLS] of the comment; the encoder then runs on that sequence.
    """

    def __init__(self, model, mode: str, context_dim: int):
        super().__init__()
        self.model, self.mode = model, mode
        d = model.config.hidden_size
        if mode == "concat":
            model.classifier = nn.Linear(2 * d, model.config.num_labels)
        else:
            self.proj = nn.Linear(context_dim, d)

    @property
    def classifier(self):
        return self.model.classifier

    def __setattr__(self, name, value):
        # ChainBert replaces the head: on the wrapped model (nn.Module would register it here)
        if name == "classifier":
            self.model.classifier = value
        else:
            super().__setattr__(name, value)

    @property
    def device(self):
        return self.model.device

    @property
    def dtype(self):
        return self.model.dtype

    def forward(self, input_ids, attention_mask, token_type_ids=None, ctx_input_ids=None, ctx_attention_mask=None, ctx_vec=None, labels=None):
        m = self.model
        if self.mode == "concat":
            h = [
                m.base_model(input_ids=i, attention_mask=a).pooler_output
                for i, a in ((input_ids, attention_mask), (ctx_input_ids, ctx_attention_mask))
            ]
            return SequenceClassifierOutput(logits=m.classifier(m.dropout(torch.cat(h, -1))))
        emb = m.get_input_embeddings()(input_ids)
        x = torch.cat([emb[:, :1], self.proj(ctx_vec).to(emb.dtype)[:, None], emb[:, 1:]], 1)
        # [CLS], context token, comment tokens: the context token is always attended
        mask = torch.cat([attention_mask[:, :1], attention_mask], 1)
        # Position and token-type embeddings are added by the model, as for token ids
        return SequenceClassifierOutput(logits=m(inputs_embeds=x, attention_mask=mask).logits)

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), f"{path}/context_model.pt")


class ContextBert(Bert):
    """Bert fine-tuned on a comment and its context (a video's yt_title or yt_description), with
    the four context-injection methods of Brook & Markov (2025, "Leveraging LLMs for Context-Aware
    Implicit Textual and Multimodal Hate Speech Detection"), adapted to a fine-tuned encoder:

    - "append" (Append & Embed): one input, [CLS] comment [SEP] context [SEP].
    - "concat" (Embed & Concat): comment and context encoded separately by the same encoder,
      the head on both pooled outputs.
    - "embed" (Context-Embed): the context embedded by a frozen sentence encoder
      (`context_encoder`, mean pooling, normalised; an empty context is a zero vector),
      projected to one token embedding and inserted after [CLS] of the comment.
    - "enhance" (LLM Enhance): an LLM's rewrite of comment + context into one text
      (`src/enhance_context.py`), read from `enhanced_file`, as the only input.

    X has two columns, [comment, context] (pipeline `--context`). max_seq_length caps the
    comment and the context each, except in "append", where it caps the pair (the longer one
    is truncated first).
    """

    _output_name = "ctx_bert"

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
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
        context_mode: str = "append",  # "append" | "concat" | "embed" | "enhance"
        context_encoder: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # "embed" only
        enhanced_file: str | None = None,  # "enhance" only: TSV from src/enhance_context.py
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
        self.context_mode = context_mode
        self.context_encoder = context_encoder
        self.enhanced_file = enhanced_file

    def _two_inputs(self) -> bool:
        return self.context_mode in ("concat", "embed")

    def _load_base_model(self, name, tokenizer):
        model = super()._load_base_model(name, tokenizer)
        if self._two_inputs():
            model = ContextModel(model, self.context_mode, AutoConfig.from_pretrained(self.context_encoder).hidden_size)
        return model

    def _load_trained_model(self, tokenizer):
        if not self._two_inputs():
            return super()._load_trained_model(tokenizer)
        model = self._load_base_model(self.model_type, tokenizer)
        model.load_state_dict(torch.load(f"{self.load_path}/context_model.pt"))
        return model

    def _loss_func(self):
        if not self._two_inputs():
            return None  # the model's own loss
        return context_loss(self.multi_label_)

    def _to_ds(self, X, y=None) -> Dataset:
        text, context = np.asarray(X).T.tolist()
        if self.context_mode == "enhance":
            return super()._to_ds(enhance(text, context, self.enhanced_file), y)
        tok, max_len = self.tokenizer_, self.max_seq_length
        if self.context_mode == "append":
            data = dict(tok(text, context, truncation="longest_first", max_length=max_len))
        else:
            data = dict(tok(text, truncation=True, max_length=max_len))
        if self.context_mode == "concat":
            ctx = tok(context, truncation=True, max_length=max_len)
            data |= {"ctx_input_ids": ctx["input_ids"], "ctx_attention_mask": ctx["attention_mask"]}
        if self.context_mode == "embed":
            device = "cuda" if self._cuda() else "cpu"
            data["ctx_vec"] = embed_contexts(context, self.context_encoder, self.max_seq_length, self.eval_batch_size, device).tolist()
        if y is not None:
            data["label"] = (y.astype(float) if self.multi_label_ else np.searchsorted(self.classes_, y)).tolist()
        return Dataset.from_dict(data)

    def _collate(self, features):
        if not self._two_inputs():
            return super()._collate(features)
        features = as_rows(features)
        batch = super()._collate([{k: v for k, v in f.items() if not k.startswith("ctx_")} for f in features])
        if self.context_mode == "concat":
            ctx = self.tokenizer_.pad(
                [{"input_ids": f["ctx_input_ids"], "attention_mask": f["ctx_attention_mask"]} for f in features],
                return_tensors="pt",
            )
            batch["ctx_input_ids"], batch["ctx_attention_mask"] = ctx["input_ids"], ctx["attention_mask"]
        else:
            batch["ctx_vec"] = torch.tensor([f["ctx_vec"] for f in features])
        return batch


class ContextChainBert(ChainBert, ContextBert):
    """`ChainBert` (subtask C) with `ContextBert`'s context injection: the chain heads replace
    the classifier of the encoder that `context_mode` builds ("concat": they read the pooled
    comment and context). Loss, prediction and `head_lr` (chain weights V only) as
    `ChainBert`, inputs as `ContextBert`.
    """

    _output_name = "ctx_chain_bert"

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
        context_mode: str = "append",  # "append" | "concat" | "embed" | "enhance"
        context_encoder: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # "embed" only
        enhanced_file: str | None = None,  # "enhance" only: TSV from src/enhance_context.py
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
            n_chains=n_chains,
            propagation=propagation,
        )
        self.context_mode = context_mode
        self.context_encoder = context_encoder
        self.enhanced_file = enhanced_file

    def _load_trained_model(self, tokenizer):
        # "concat" / "embed": the whole model, chain heads included, is in context_model.pt
        if self._two_inputs():
            return ContextBert._load_trained_model(self, tokenizer)
        return super()._load_trained_model(tokenizer)
