import numpy as np
import torch
from datasets import Dataset
from sklearn.utils.validation import check_is_fitted
from transformers import DataCollatorForSeq2Seq

from globals import IDENTITY_CLASSES, SEED, TARGET_CLASSES
from models.base import _HFClassifier
from models.llama import Llama
from models.multitask import _MultiTask


class GenerativeLlama(Llama):
    """Llama fine-tuned (LoRA, causal-LM loss) to generate the subtask C answer after the prompt:

        target: group
        identities: l, g

    Training: plain SFT on prompt + answer + EOS; only the answer tokens are labelled
    (the prompt and the fixed "\\ntarget:" cue get -100).

    Prediction (greedy): the target-type probabilities are the softmax over the next-token
    logits of the two target words after "target:"; the identities line is then generated
    after the argmax target word (or the gold one, `predict_proba(X, target=...)`), so the
    identities are conditioned on the target type. Generation gives no per-label scores:
    identity columns are 1.0 for generated codes, 0.0 otherwise, so the identity threshold
    has no effect (threshold tuning is a no-op).

    Few-shot: with `n_shots` > 0, fit draws that many training rows per target type (with
    `seed`), shuffles them and fills them into the prompt's `{examples}` placeholder as
    "Comment: <text>\\nAnswer:\\ntarget: <type>\\nidentities: <codes>" blocks.

    `prompt` (with `{text}`, ending with a cue like "Answer:") is not saved with the
    adapter: pass the same one with `load_path`.
    """

    _output_name = "gen_llama"
    head = "lm"  # Llama's causal-LM paths: left padding, CAUSAL_LM adapter
    verbalizer = None
    n_target_type = len(TARGET_CLASSES)
    decide = _MultiTask.decide

    def __init__(
        self,
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        learning_rate: float = 2e-4,
        training_epochs: int = 2,
        max_seq_length: int = 1024,
        train_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        weight_decay: float = 0.01,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        eval_batch_size: int = 8,
        threshold: float = 0.5,
        prompt: str | None = None,
        max_new_tokens: int = 24,  # the identities line: at most 9 codes and commas
        n_shots: int = 0,  # few-shot examples per target type, drawn from the training rows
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
        self.max_new_tokens = max_new_tokens
        self.n_shots = n_shots
        self.save_path = save_path
        self.load_path = load_path
        self.seed = seed
        self.use_cuda = use_cuda

    def fit(self, X, y):
        X, y, k = np.asarray(X), np.asarray(y), self.n_target_type
        rng = np.random.default_rng(self.seed)
        types = y[:, :k].argmax(1)
        idx = rng.permutation(np.concatenate(
            [rng.choice(np.flatnonzero(types == t), self.n_shots, replace=False) for t in range(k)]
        ))
        self.examples_ = "".join(
            f"Comment: {X[i]}\nAnswer:\ntarget: {TARGET_CLASSES[types[i]]}\n"
            f"identities: {', '.join(c for c, v in zip(IDENTITY_CLASSES, y[i, k:]) if v)}\n\n"
            for i in idx
        )
        return _HFClassifier.fit(self, X, y)  # skip Llama's multi-label check for head="lm"

    def _loss_func(self):
        return None  # the causal LM's own loss on `labels`

    def _encode(self, text):
        return self.tokenizer_.encode(text, add_special_tokens=False)

    def _prompt_ids(self, X) -> list[list[int]]:
        """Prompt + "\\ntarget:" per text; the text (not the prompt) is truncated to max_seq_length."""
        tok = self.tokenizer_
        ids = tok([str(x) for x in X], add_special_tokens=False, truncation=True, max_length=self.max_seq_length)["input_ids"]
        texts = tok.batch_decode(ids, clean_up_tokenization_spaces=False)
        prompt = self.prompt or "{text}"
        return tok([prompt.format(text=t, examples=self.examples_) + "\ntarget:" for t in texts])["input_ids"]

    def _target_ids(self) -> list[list[int]]:
        """Tokens of " <target word>\\nidentities:" per target type; tokenized apart from the
        prompt and the identities, as they are fed in prediction."""
        return [self._encode(f" {g}\nidentities:") for g in TARGET_CLASSES]

    def _to_ds(self, X, y) -> Dataset:
        k, eos = self.n_target_type, self.tokenizer_.eos_token_id
        heads = self._target_ids()
        input_ids, labels = [], []
        for p, row in zip(self._prompt_ids(X), np.asarray(y)):
            codes = ", ".join(c for c, v in zip(IDENTITY_CLASSES, row[k:]) if v)
            answer = heads[row[:k].argmax()] + self._encode(f" {codes}") + [eos]
            input_ids.append(p + answer)
            labels.append([-100] * len(p) + answer)
        return Dataset.from_dict({"input_ids": input_ids, "attention_mask": [[1] * len(i) for i in input_ids], "labels": labels})

    def _collate(self, features):
        # Pads input_ids and labels (with -100) on the tokenizer's (left) side
        batch = DataCollatorForSeq2Seq(self.tokenizer_, label_pad_token_id=-100)(features)
        batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        # Answers are right-aligned: logits only for them (+1 for the last prompt token)
        k = int((batch["labels"] != -100).sum(1).max()) + 1
        batch["logits_to_keep"] = k
        batch["labels"] = batch["labels"][:, -k:]
        return batch

    def _extra_inputs(self, X) -> dict[str, np.ndarray]:
        """Per-row model inputs besides the token ids (one array row per text), for predict_proba."""
        return {}

    def _pad(self, ids, device):
        batch = self.tokenizer_.pad({"input_ids": ids}, return_tensors="pt").to(device)
        return batch["input_ids"], batch["attention_mask"]

    def _parse(self, text: str) -> np.ndarray:
        """Identity indicator row from a generated identities line; unknown codes are dropped."""
        codes = {c.strip() for c in text.split("\n")[0].split(",")}
        return np.array([float(c in codes) for c in IDENTITY_CLASSES])

    @torch.no_grad()
    def predict_proba(self, X, target=None):
        """(n, 2 + 9): target-type probabilities | identity indicators (generated codes).

        `target`: gold (n, 2) one-hot target types to generate the identities after
        (teacher forcing); the target-type columns stay the model's predictions.
        """
        check_is_fitted(self)
        self.model_.eval()
        device = next(self.model_.parameters()).device
        prompts, heads = self._prompt_ids(X), self._target_ids()
        word_ids = [h[0] for h in heads]  # first token of " group" / " individual"
        extra = self._extra_inputs(X)
        order = np.argsort([-len(p) for p in prompts], kind="stable")  # as in the base class

        out = []
        for s in range(0, len(order), self.eval_batch_size):
            idx = order[s : s + self.eval_batch_size]
            ids, mask = self._pad([prompts[i] for i in idx], device)
            more = {k: torch.as_tensor(v[idx]).to(device) for k, v in extra.items()}
            with torch.autocast("cuda", dtype=self._half_dtype(), enabled=self._cuda()):
                logits = self.model_(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                    logits_to_keep=1,
                    **more,
                ).logits[:, -1, word_ids]
                p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                g = (np.asarray(target)[idx] if target is not None else p).argmax(1)
                ids, mask = self._pad([prompts[i] + heads[j] for i, j in zip(idx, g)], device)
                gen = self.model_.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,  # the config turns it off for training
                    **more,
                )
            texts = self.tokenizer_.batch_decode(gen[:, ids.shape[1] :], skip_special_tokens=True)
            out.append(np.hstack([p, np.stack([self._parse(t) for t in texts])]))
        return np.concatenate(out, axis=0)[np.argsort(order)]

    def predict(self, X):
        return self.decide(self.predict_proba(X))
