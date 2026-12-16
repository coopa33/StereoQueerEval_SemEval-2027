#!/bin/bash
# Submit every comparison run of the notebook (sections 5-16) to Snellius. On the login node, from the repo root:
#   bash scripts/snellius_submit.sh
# Four array jobs, one run per task: enhance (section 5), main, fa (section 16), and ctx (sections 10, 11, 15),
# which starts once all enhance tasks have succeeded.
set -e
mkdir -p outputs/logs
.venv/bin/python scripts/snellius_commands.py
tasks() { echo "1-$(wc -l < "outputs/snellius/$1.txt")"; }
enhance=$(sbatch --parsable -J enhance -t 04:00:00 --array="$(tasks enhance)" scripts/snellius_run.sh outputs/snellius/enhance.txt)
sbatch -J main --array="$(tasks main)" scripts/snellius_run.sh outputs/snellius/main.txt
sbatch -J fa --array="$(tasks fa)" scripts/snellius_run.sh outputs/snellius/fa.txt
sbatch -J ctx --dependency=afterok:"$enhance" --array="$(tasks ctx)" scripts/snellius_run.sh outputs/snellius/ctx.txt
