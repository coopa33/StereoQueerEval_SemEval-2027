from globals import SEED
from models.base import _HFClassifier

class Bert(_HFClassifier):
    """Encoder (BERT-style) with a sequence-classification head.

    The whole model is fine-tuned (no LoRA). `save_path` stores the full model,
    and `load_path` loads it back as is. Works with any encoder checkpoint that
    `AutoModelForSequenceClassification` supports (BERT, RoBERTa, XLM-R, ...). Encoder and
    classification head learn at `learning_rate` (the standard recipe, Devlin et al., 2019).
    Defaults: the small-dataset baseline of Mosbach et al. (2021): learning rate 2e-5, batch 16,
    weight decay 0.01, 10% warmup, 20 epochs.

    `freeze_encoder=True`: the pretrained encoder stays fixed and only the head learns (a
    linear probe on the pretrained features: the untuned counterpart of fine-tuning).
    """

    _output_name = "bert_cls"
    _warmup = 0.1  # 10% of the steps, as BERT's fine-tuning code and Mosbach et al. (2021)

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
        freeze_encoder: bool = False,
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
        self.seed = seed
        self.use_cuda = use_cuda
        self.freeze_encoder = freeze_encoder

    def _prepare_for_training(self, model):
        if self.freeze_encoder:
            model.base_model.requires_grad_(False)  # the encoder; the head (and chain weights) still learn
        return super()._prepare_for_training(model)
