# Default hyperparameters and pipeline specs

What a run uses when nothing is overridden. Taken from the code on branch `eda`. If you change a default, update this file too.

Sources: [src/models.py](src/models.py), [src/pipeline.py](src/pipeline.py), [src/tune.py](src/tune.py), [src/load_data.py](src/load_data.py), [src/globals.py](src/globals.py), [scripts/run_experiments.sh](scripts/run_experiments.sh).

## Model classes

Both classes are sklearn-style wrappers around `AutoModelForSequenceClassification` (`Llama` with `head="lm"`: `AutoModelForCausalLM`) and train with the Hugging Face `Trainer`.

### `Llama`: decoder + classification head or LM head, (Q)LoRA

| Hyperparameter | Default | Notes |
|---|---|---|
| `model_type` | `unsloth/Meta-Llama-3.1-8B-bnb-4bit` | Llama 3.1 8B (base, not instruct), pre-quantized to 4-bit NF4. A pre-quantized checkpoint trains with QLoRA (needs CUDA); a normal one with plain LoRA |
| `learning_rate` | `2e-4` | QLoRA (Dettmers et al., 2023) for 7B/13B; Unsloth's recommended start |
| `training_epochs` | `2` | middle of Unsloth's recommended 1–3 |
| `max_seq_length` | `1024` | tokens; longer inputs are truncated (with a `prompt`: the text only) |
| `train_batch_size` | `8` | per device |
| `gradient_accumulation_steps` | `1` | effective batch size = 8 |
| `weight_decay` | `0.01` | |
| `r` (LoRA rank) | `16` | |
| `lora_alpha` | `16` | scaling alpha/r = 1 |
| `lora_dropout` | `0.05` | |
| `eval_batch_size` | `32` | prediction only |
| `threshold` | `0.5` | binary targets only, applied to P(second class) |
| `prompt` | `None` | `pipeline.py --prompt-file FILE` (final newline stripped). Template with a `{text}` placeholder, e.g. `"Text: {text}\nDoes the text contain a stereotype? Answer:"`. Only the text is truncated, so the end of the prompt is always kept. Literal braces must be written `{{` / `}}` |
| `head` | `"cls"` | `"cls"`: classification head (`score`). `"lm"`: the pretrained LM head (see below). `"lm"` needs a `prompt` and does not support multi-label targets |
| `verbalizer` | `None` | `head="lm"` only: class → answer word, e.g. `{"no": "no", "yes_implicit": "implicit", "yes_explicit": "explicit"}`. Default: the class names. The words' first tokens must all differ (an error otherwise). In a voting ensemble the classes are passed on as `0..K-1` in sorted order, so key it by those, e.g. `{0: "no", 1: "yes"}` |
| `use_cuda` | `False` | 4-bit loading fails without `use_cuda=True` (`--use-cuda`) |

Fixed (not configurable):

- **LoRA target modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (all attention and MLP projections). `bias="none"`, `task_type=SEQ_CLS` (`head="lm"`: `CAUSAL_LM`).
- **Classification head** (`head="cls"`, `score`): a new linear layer on the hidden state of the last non-padding token. It is trained in full (PEFT `modules_to_save`) and kept out of 4-bit quantization.
- **LM head** (`head="lm"`): the class probabilities are the softmax over the next-token logits, at the last position, of the first token of each class word (with a leading space, as it follows e.g. `Answer:`). Only the last position's logits are computed (`logits_to_keep=1`). Training: cross-entropy on those logits; only LoRA is trained, `lm_head` stays frozen (and is upcast to fp32 by the k-bit preparation, about 1 GB more GPU memory than `head="cls"`). Inputs are left-padded, with `position_ids` counted from the first real token.
- **Quantization**: the checkpoint's own settings (NF4). The compute dtype is bf16 on GPUs that support it in hardware (Ampere and newer), otherwise fp16. With a checkpoint that is not pre-quantized: NF4, double quantization, same compute dtype.
- **k-bit preparation**: with 4-bit, `prepare_model_for_kbit_training` runs first. This turns on gradient checkpointing and upcasts the parameters that are not quantized to fp32.
- **Saved model**: the LoRA adapter and head only (`head="lm"`: the adapter only). Loading puts them back on top of `model_type`. `prompt`, `head` and `verbalizer` are not saved: pass the same values when loading. A `head` that does not match the saved adapter raises an error.

### `Bert`: encoder, full fine-tuning

| Hyperparameter | Default | Notes |
|---|---|---|
| `model_type` | `bert-base-cased` | English-only checkpoint. For IT/NL, pass a multilingual one, e.g. `xlm-roberta-base` |
| `learning_rate` | `2e-5` | Mosbach et al. (2021), small-dataset baseline |
| `training_epochs` | `20` | Mosbach et al. (2021): train longer on small datasets |
| `max_seq_length` | `256` | |
| `train_batch_size` | `16` | |
| `gradient_accumulation_steps` | `1` | effective batch size = 16 |
| `weight_decay` | `0.01` | |
| `eval_batch_size` | `64` | |
| `threshold` | `0.5` | binary targets only |
| `use_cuda` | `False` | |

All weights are trained (no LoRA). The saved model is the full model.

### Shared training settings (both classes)

| Setting | Value |
|---|---|
| Optimizer | `Trainer` default (AdamW) |
| LR schedule | linear decay |
| Warmup | linear, 10% of total steps for the encoders (`Bert._warmup`, as BERT's fine-tuning code and Mosbach et al., 2021), 3% for the decoders (`_HFClassifier._warmup`, QLoRA's default) |
| Mixed precision | bf16 if the GPU supports it in hardware, otherwise fp16; fp32 on CPU |
| Batching | `group_by_length` (texts of similar length are batched together), dynamic padding |
| Tokenizer | right padding (`Llama` with `head="lm"`: left); `pad_token = eos_token` if the tokenizer has none |
| Truncation | at `max_seq_length` (`Llama` with a `prompt`: the text only, the prompt's tokens come on top) |
| Checkpointing | none during training (`save_strategy="no"`) |
| Seed | `42` (`SEED` in `globals.py`, used for the Trainer, data splits, subsampling and Optuna) |
| Class weighting | none (plain cross-entropy) |
| Gradient accumulation | the loss is divided by the accumulation steps (also for the custom loss of `head="lm"`) |
| Early stopping / validation during training | none |

**Prediction**: softmax over the logits (`head="lm"`: over the class words' logits). For binary targets the label is `P(second class) >= threshold`, with classes in sorted order (for `stereotype`: `no`, `yes`, so the threshold is on P(`yes`)). For targets with more classes, argmax.

## Data and evaluation

| Spec | Value |
|---|---|
| Data | official training TSVs only (EN 2,989, IT 2,400, NL 2,238 rows). The FA dev set is not used |
| Default language / input / target | `EN` / `yt_comment` / `stereotype` |
| Missing values | rows with a missing input or target are dropped |
| Several input columns | joined into one text as `"<column>: <text>"`, one per line, in the order given |
| Train/test split | 70 / 30 (`--test-size 0.3`), stratified by label (not stratified if a class has a single row), seed 42 |
| Metric | macro-F1 on the 30% held-out split (`sklearn.metrics.f1_score(average="macro")`), plus a per-class report |
| Predictions | `outputs/predictions/<model>_<lang>_<inputs>_<target>_<timestamp>.csv` with gold, predicted and per-class probabilities |

Note: `target` (subtask C) is treated as a single-label problem here, with each distinct string such as `group_lgbtqia+` as its own class. The official subtask C score (0.5 × target macro-F1 + 0.5 × identity macro-F1) is not computed by `pipeline.py`. Use `Evaluation Scripts/task_c_evaluation.py` for that.

## Hyperparameter tuning (`src/tune.py`)

| Spec | Value |
|---|---|
| Library / sampler | Optuna, TPE (seed 42), maximize |
| Trials | 20 by default (`--n-trials`) |
| Split | the same 30% test rows as `pipeline.py` are held out. The other 70% are split 80/20 (`--dev-size 0.2`) into train/dev, stratified, seed 42 |
| Objective | dev macro-F1 |
| Threshold | for binary targets, tuned on dev for each trial over 0.05–0.95 in steps of 0.01. The best value is saved with the params |
| Not tuned | `model_type`, `max_seq_length`, and the Llama `train_batch_size` |
| Out-of-memory trials | pruned |
| Output | `outputs/tuning/<model>_<lang>_<inputs>_<target>/` with `study.db`, `trials.csv`, `best_params.json` |

### Search spaces

**Llama**

| Parameter | Range |
|---|---|
| `learning_rate` | 5e-5 to 5e-4 (log scale) |
| `training_epochs` | 1 to 3 |
| `gradient_accumulation_steps` | {1, 2, 4} (batch size stays 8, so the effective batch size is 8, 16 or 32) |
| `r` | {8, 16, 32} |
| `lora_alpha` | `r × {1, 2}` |
| `lora_dropout` | 0.0 to 0.1 |
| `weight_decay` | 0.0 to 0.1 |

**Bert**

| Parameter | Range |
|---|---|
| `learning_rate` | 1e-5 to 5e-5 (log scale) |
| `training_epochs` | 3 to 20 |
| `train_batch_size` | {16, 32} |
| `weight_decay` | 0.0 to 0.1 |

`pipeline.py --params-file best_params.json` uses the tuned values. Options given on the command line override them.

## Experiment script (`scripts/run_experiments.sh`)

Defaults: both models, EN only, target `stereotype`, input `yt_comment`, `--use-cuda`, Llama in 4-bit, and the class defaults above for everything else. The other targets and the input combinations (`yt_title yt_comment`, `yt_title yt_description yt_comment`) are in the script but commented out. `USE_TUNED=1` loads `best_params.json` for each run.

## Unused

`MAX_LEN = 256` and `CONTEXTS` in `globals.py` are not used. The sequence length comes from each class's `max_seq_length`.
