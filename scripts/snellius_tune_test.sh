#!/bin/bash
#SBATCH -J tune_test
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -o outputs/logs/tune_test_%j.out

# Test run: one Optuna trial of Llama (LM head) on subtask A, 300 rows.
# Submit from the repo root:  sbatch scripts/snellius_tune_test.sh

# Snellius does not pass your shell's variables to the job: set them here.
# No modules needed: uv brings its own Python, and the torch wheel brings CUDA.
export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi

python src/tune.py --model llama --language EN --target stereotype --test-size 0.2 \
    --prompt-file prompts/stereotype.txt --set head=lm \
    --sample 300 --n-trials 1 --use-cuda \
    --out-dir outputs/tuning/snellius_test
