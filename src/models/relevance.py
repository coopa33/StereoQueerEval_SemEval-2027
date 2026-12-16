import numpy as np
from datasets import Dataset
from scipy.special import softmax

from globals import IDENTITY_CLASSES, SEED, TARGET_CLASSES
from models.base import _HFClassifier
from models.llama import Llama
from models.multitask import _MultiTask

# Who each identity code stands for, in the identity questions
IDENTITY_NAMES = {
    "l": "lesbian people",
    "g": "gay people",
    "b": "bisexual people",
    "t": "transgender people",
    "q": "queer people",
    "i": "intersex people",
    "a": "asexual people",
    "nb": "non-binary people",
    "lgbtqia+": "the LGBTQIA+ community as a whole",
}
# One question for the target type, then one yes/no question per identity
QUESTIONS = [
    "Is the hate aimed at a group of people or at a specific person?\n"
    "Reply with exactly one lowercase word, group or individual, and nothing else."
] + [
    f"Is the hate aimed at {IDENTITY_NAMES[c]}?\nReply with exactly one lowercase word, yes or no, and nothing else."
    for c in IDENTITY_CLASSES
]
# Answer words, as read from the LM head: target type, then no / yes
WORDS = [*TARGET_CLASSES, "no", "yes"]


class RelevanceLlama(Llama):
    """One-step decoder for subtask C without training (zero-shot / few-shot, `--zero-shot`):
    binary relevance with the pretrained LM head. Every comment is asked one question per
    label, each prompt scored in one forward pass:

    - target type: P(group) / P(individual), softmax over the next-token logits of the two words;
    - each identity: P(yes), softmax over the logits of "no" / "yes" to "Is the hate aimed at
      <identity>?" (`QUESTIONS`).

    The identities are independent of each other and of the target type, as in the encoder
    models; `decide` takes the argmax target type and the identities >= threshold (at least
    the top one).

    `prompt` has `{question}`, `{examples}` and `{text}` (prompts/target_relevance_chat.txt).
    Few-shot: with `n_shots` > 0, fit draws per question that many training rows per answer
    (group / individual; yes / no; all of them if fewer), shuffled, as
    "Comment: <text>\\nAnswer: <word>" blocks. With `chat=True` the prompt is one user turn
    of the chat template and the answer word starts the assistant's reply.

    No fine-tuning: fit only loads the pretrained model, so run it with `--zero-shot`.
    """

    _output_name = "br_llama"
    questions, words = QUESTIONS, WORDS  # one prompt per question; the answer words read from the LM head
    head = "lm"  # Llama's causal-LM paths: left padding, last-position logits
    verbalizer = None
    n_target_type = len(TARGET_CLASSES)
    decide = _MultiTask.decide

    def __init__(
        self,
        model_type: str = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        max_seq_length: int = 1024,
        eval_batch_size: int = 8,
        threshold: float = 0.5,
        prompt: str | None = None,
        n_shots: int = 0,  # few-shot examples per question and answer, from the training rows
        chat: bool = False,  # prompt as a user turn of the chat template (instruct models)
        load_path: str | None = None,  # --zero-shot: the pretrained model (model_type)
        seed: int = SEED,
        use_cuda: bool = False,
    ):
        self.model_type = model_type
        self.max_seq_length = max_seq_length
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.prompt = prompt
        self.n_shots = n_shots
        self.chat = chat
        self.load_path = load_path
        self.seed = seed
        self.use_cuda = use_cuda

    def fit(self, X, y):
        X, y, k = np.asarray(X), np.asarray(y), self.n_target_type
        rng = np.random.default_rng(self.seed)
        # The answer of every training row to every question
        answers = [np.array(TARGET_CLASSES)[y[:, :k].argmax(1)]] + [
            np.where(y[:, k + j], "yes", "no") for j in range(len(IDENTITY_CLASSES))
        ]
        self.question_examples_: list[str] = []
        for a in answers:
            rows = [np.flatnonzero(a == w) for w in np.unique(a)]
            idx = rng.permutation(np.concatenate([rng.choice(r, min(self.n_shots, len(r)), replace=False) for r in rows]))
            self.question_examples_.append("".join(f"Comment: {X[i]}\nAnswer: {a[i]}\n\n" for i in idx))
        return _HFClassifier.fit(self, X, y)  # loads the model (load_path); skips Llama's checks

    def _label_token_ids(self) -> list[int]:
        """First token of each answer word (`WORDS`), as it follows the prompt."""
        space = "" if self.chat else " "
        return [self.tokenizer_.encode(f"{space}{w}", add_special_tokens=False)[0] for w in self.words]

    def _to_ds(self, X, y=None) -> Dataset:
        """One prompt per comment and question, comment by comment; the comment (not the
        prompt) is truncated to max_seq_length."""
        tok = self.tokenizer_
        ids = tok([str(x) for x in X], add_special_tokens=False, truncation=True, max_length=self.max_seq_length)["input_ids"]
        texts = tok.batch_decode(ids, clean_up_tokenization_spaces=False)
        prompt = self.prompt or "{question}\n\n{examples}Comment: {text}"
        prompts = [prompt.format(text=t, question=q, examples=e) for t in texts for q, e in zip(self.questions, self.question_examples_)]
        if self.chat:
            prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        return Dataset.from_dict(dict(tok(prompts, add_special_tokens=not self.chat)))

    def _proba(self, logits):
        return logits  # the answer-word logits; predict_proba normalises them per question

    def predict_proba(self, X):
        """(n, 2 + 9): [P(group), P(individual)] | P(yes) per identity."""
        z = super().predict_proba(X).reshape(len(X), len(self.questions), len(self.words))
        target = softmax(z[:, 0, :2], axis=-1)
        identity = softmax(z[:, 1:, 2:], axis=-1)[..., 1]
        return np.hstack([target, identity])

    def predict(self, X):
        return self.decide(self.predict_proba(X))
