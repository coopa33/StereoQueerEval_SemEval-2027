#!/bin/bash
#SBATCH -J sqe
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -o outputs/logs/%x_%A_%a.out

# Array job: task i runs line i of a task list from scripts/snellius_commands.py.
# Submitted by scripts/snellius_submit.sh; to rerun one failed task, from the repo root:
#   sbatch -J main --array=17 scripts/snellius_run.sh outputs/snellius/main.txt

# Snellius does not pass your shell's variables to the job: set them here.
export HF_HOME=/scratch-shared/$USER/hf  # models from scripts/snellius_download.sh (large files: scratch, not home)
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
cmd=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "$cmd"
bash -c "$cmd"
