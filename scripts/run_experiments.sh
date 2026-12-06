#!/usr/bin/env bash
# Run the classification pipeline for every model / target / input combination.
# Currently English only, on CUDA.
#
# Usage (from anywhere):
#   bash scripts/run_experiments.sh
#   PYTHON="uv run python" EPOCHS=3 bash scripts/run_experiments.sh
#   MODELS="bert" BERT_MODEL_TYPE=roberta-base bash scripts/run_experiments.sh
#   SAMPLE=200 bash scripts/run_experiments.sh        # quick smoke test
#   USE_TUNED=1 bash scripts/run_experiments.sh       # use src/tune.py results
#   MODELS="llama" HEAD=lm PROMPT_FILE=prompts/stereotype.txt bash scripts/run_experiments.sh
#
# Each run writes a log to outputs/logs/, the trained model to outputs/models/,
# and its predictions to outputs/predictions/ (done by src/pipeline.py).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ----------------------------------------------------------------- settings
# Leave a setting empty to use the model class's default (see src/models.py).
PYTHON="${PYTHON:-python}"
read -r -a MODELS <<< "${MODELS:-llama bert}"
# Pre-quantized checkpoint = 4-bit QLoRA; a normal checkpoint = full precision LoRA
LLAMA_MODEL_TYPE="${LLAMA_MODEL_TYPE:-unsloth/Meta-Llama-3.1-8B-bnb-4bit}"
BERT_MODEL_TYPE="${BERT_MODEL_TYPE:-bert-base-cased}"
EPOCHS="${EPOCHS:-}"                 # defaults: llama 1, bert 3
LR="${LR:-}"                         # defaults: llama 2e-4, bert 2e-5
BATCH_SIZE="${BATCH_SIZE:-}"         # defaults: llama 8, bert 16
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-}" # defaults: llama 1024, bert 256
R="${R:-}"                           # LoRA rank, llama only (default 16)
HEAD="${HEAD:-}"                     # llama only: cls (default) or lm
PROMPT_FILE="${PROMPT_FILE:-}"       # llama only: prompt template file with a {text} placeholder
SAMPLE="${SAMPLE:-}"                 # empty = use all rows
USE_TUNED="${USE_TUNED:-0}"          # 1 = load outputs/tuning/<run name>/best_params.json

LANGUAGES=("EN")

TARGETS=(
    "stereotype"
    # "hate_speech"
    # "target"
    )

INPUTS=(
    "yt_comment"
    # "yt_title yt_comment"
    # "yt_title yt_description yt_comment"
)

# ----------------------------------------------------------------- run
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="outputs/logs/$STAMP"
MODEL_DIR="outputs/models/$STAMP"
mkdir -p "$LOG_DIR" "$MODEL_DIR"

COMMON_ARGS=(--use-cuda)
[[ -n "$EPOCHS" ]] && COMMON_ARGS+=(--set "training_epochs=$EPOCHS")
[[ -n "$LR" ]] && COMMON_ARGS+=(--set "learning_rate=$LR")
[[ -n "$BATCH_SIZE" ]] && COMMON_ARGS+=(--set "train_batch_size=$BATCH_SIZE")
[[ -n "$MAX_SEQ_LENGTH" ]] && COMMON_ARGS+=(--set "max_seq_length=$MAX_SEQ_LENGTH")
[[ -n "$SAMPLE" ]] && COMMON_ARGS+=(--sample "$SAMPLE")

failed=()
total=0

for model in "${MODELS[@]}"; do
    case "$model" in
        llama)
            MODEL_ARGS=(--model llama --set "model_type=$LLAMA_MODEL_TYPE")
            [[ -n "$R" ]] && MODEL_ARGS+=(--set "r=$R")
            [[ -n "$HEAD" ]] && MODEL_ARGS+=(--set "head=$HEAD")
            [[ -n "$PROMPT_FILE" ]] && MODEL_ARGS+=(--prompt-file "$PROMPT_FILE")
            label="llama"
            [[ "$HEAD" == "lm" ]] && label="llama-lm"
            ;;
        bert)
            MODEL_ARGS=(--model bert --set "model_type=$BERT_MODEL_TYPE")
            label="bert"
            ;;
        *)
            echo "Unknown model '$model' (use llama and/or bert)" >&2
            exit 2
            ;;
    esac

    for lang in "${LANGUAGES[@]}"; do
        for target in "${TARGETS[@]}"; do
            for input in "${INPUTS[@]}"; do
                total=$((total + 1))
                name="${label}_${lang}_${input// /+}_${target}"
                log="$LOG_DIR/$name.log"
                echo "=== [$total] $name  (log: $log)"

                RUN_ARGS=()
                if [[ "$USE_TUNED" == "1" ]]; then
                    params="outputs/tuning/$name/best_params.json"
                    if [[ -f "$params" ]]; then
                        RUN_ARGS+=(--params-file "$params")
                    else
                        echo "!!! no $params; using defaults"
                    fi
                fi

                # $input is intentionally unquoted so multiple columns become separate args
                # shellcheck disable=SC2086
                if ! $PYTHON src/pipeline.py \
                    "${MODEL_ARGS[@]}" \
                    --language "$lang" \
                    --input $input \
                    --target "$target" \
                    --save-path "$MODEL_DIR/$name" \
                    "${COMMON_ARGS[@]}" \
                    ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} \
                    2>&1 | tee "$log"; then
                    echo "!!! $name failed"
                    failed+=("$name")
                    continue
                fi
                grep "macro-F1" "$log" || true
            done
        done
    done
done

# ----------------------------------------------------------------- summary
echo
echo "=== Summary ($total runs, ${#failed[@]} failed) — logs in $LOG_DIR"
grep -H "macro-F1" "$LOG_DIR"/*.log | sed "s|$LOG_DIR/||; s|\.log:\[eval\]||"
if ((${#failed[@]})); then
    printf 'Failed: %s\n' "${failed[@]}"
    exit 1
fi
