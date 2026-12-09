from globals import SEED
from models.base import _HFClassifier

class Bert(_HFClassifier):
    """Encoder (BERT-style) with a sequence-classification head.

    The whole model is fine-tuned (no LoRA). `save_path` stores the full model,
    and `load_path` loads it back as is. Works with any encoder checkpoint that
    `AutoModelForSequenceClassification` supports (BERT, RoBERTa, XLM-R, ...).

    The newly initialised classification head (`model.classifier`, also the heads that
    replace it in the subtask C models) learns at `head_lr`, the pretrained encoder at
    `learning_rate`: Adam moves each weight by about the learning rate per step, so at the
    encoder's rate a head with few inputs could hardly change its output within a run.
    """

    _output_name = "bert_cls"

    def __init__(
        self,
        model_type: str = "bert-base-cased",
        learning_rate: float = 2e-5,
        head_lr: float = 1e-3,
        training_epochs: int = 8,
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
    ):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.head_lr = head_lr
        self.training_epochs = training_epochs
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.weight_decay = weight_decay
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold
        self.save_path = save_path
        self.load_path = load_path
        self.seed = seed
        self.use_cuda = use_cuda

    def _own_lr(self, model):
        return super()._own_lr(model) + [(p, self.head_lr) for p in model.classifier.parameters()]
