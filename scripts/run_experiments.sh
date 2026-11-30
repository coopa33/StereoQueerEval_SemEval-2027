#!/usr/bin/env bash
# Run the Llama classification pipeline for every target / input combination.
# Currently English only, on CUDA.
#
# Usage (from anywhere):
#   bash scripts/run_experiments.sh
#   PYTHON="uv run python" EPOCHS=3 bash scripts/run_experiments.sh
#   SAMPLE=200 bash scripts/run_experiments.sh        # quick smoke test
#
# Each run writes a log to outputs/logs/, the trained adapter to outputs/models/,
# and its predictions to outputs/predictions/ (done by src/pipeline.py).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ----------------------------------------------------------------- settings
PYTHON="${PYTHON:-python}"
MODEL_TYPE="${MODEL_TYPE:-unsloth/Llama-3.2-1B}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-2e-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-256}"
R="${R:-16}"
SAMPLE="${SAMPLE:-}"   # empty = use all rows

LANGUAGES=("EN")

TARGETS=(
    "stereotype" 
    "hate_speech" 
    "target"
    )

INPUTS=(
    "yt_comment"
    "yt_title yt_comment"
    "yt_title yt_description yt_comment"
)

# ----------------------------------------------------------------- run
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="outputs/logs/$STAMP"
MODEL_DIR="outputs/models/$STAMP"
mkdir -p "$LOG_DIR" "$MODEL_DIR"

EXTRA_ARGS=()
[[ -n "$SAMPLE" ]] && EXTRA_ARGS+=(--sample "$SAMPLE")

failed=()
total=0

for lang in "${LANGUAGES[@]}"; do
    for target in "${TARGETS[@]}"; do
        for input in "${INPUTS[@]}"; do
            total=$((total + 1))
            name="${lang}_${input// /+}_${target}"
            log="$LOG_DIR/$name.log"
            echo "=== [$total] $name  (log: $log)"

            # $input is intentionally unquoted so multiple columns become separate args
            # shellcheck disable=SC2086
            if ! $PYTHON src/pipeline.py \
                --language "$lang" \
                --input $input \
                --target "$target" \
                --model-type "$MODEL_TYPE" \
                --epochs "$EPOCHS" \
                --lr "$LR" \
                --batch-size "$BATCH_SIZE" \
                --max-seq-length "$MAX_SEQ_LENGTH" \
                --r "$R" \
                --use-cuda \
                --save-path "$MODEL_DIR/$name" \
                ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
                2>&1 | tee "$log"; then
                echo "!!! $name failed"
                failed+=("$name")
                continue
            fi
            grep "macro-F1" "$log" || true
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
