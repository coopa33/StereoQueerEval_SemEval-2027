#!/bin/bash
# Submit every comparison run of the notebook (sections 5-16, 18-24) to Snellius. On the login node, from the repo root:
#   bash scripts/snellius_submit.sh
# Ten array jobs, one run per task: enhance (section 5), main, fa (section 16), powerset (section 23), and ctx (sections 10, 11, 15),
# ctx_dec (sections 18-20, the context decoders), two_step (section 21) and soft (section 22), which start once all
# enhance tasks have succeeded; fa_enhance (section 24) and fa_ctx, which waits for fa_enhance.
# Only some lists, e.g. the context decoders once the enhance files exist (outputs/contexts/):
#   bash scripts/snellius_submit.sh ctx_dec
set -e
mkdir -p outputs/logs
.venv/bin/python scripts/snellius_commands.py
tasks() { echo "1-$(wc -l < "outputs/snellius/$1.txt")"; }
limit() { [ "$1" = ctx_dec ] && echo 04:00:00 || echo 02:00:00; }  # decoders with a long context: more than 2 h per run is possible
if [ $# -gt 0 ]; then
    for list in "$@"; do
        sbatch -J "$list" -t "$(limit "$list")" --array="$(tasks "$list")" scripts/snellius_run.sh "outputs/snellius/$list.txt"
    done
    exit
fi
enhance=$(sbatch --parsable -J enhance -t 04:00:00 --array="$(tasks enhance)" scripts/snellius_run.sh outputs/snellius/enhance.txt)
sbatch -J main --array="$(tasks main)" scripts/snellius_run.sh outputs/snellius/main.txt
sbatch -J fa --array="$(tasks fa)" scripts/snellius_run.sh outputs/snellius/fa.txt
sbatch -J powerset --array="$(tasks powerset)" scripts/snellius_run.sh outputs/snellius/powerset.txt
sbatch -J ctx --dependency=afterok:"$enhance" --array="$(tasks ctx)" scripts/snellius_run.sh outputs/snellius/ctx.txt
sbatch -J ctx_dec -t 04:00:00 --dependency=afterok:"$enhance" --array="$(tasks ctx_dec)" scripts/snellius_run.sh outputs/snellius/ctx_dec.txt
sbatch -J two_step --dependency=afterok:"$enhance" --array="$(tasks two_step)" scripts/snellius_run.sh outputs/snellius/two_step.txt
sbatch -J soft --dependency=afterok:"$enhance" --array="$(tasks soft)" scripts/snellius_run.sh outputs/snellius/soft.txt
fa_enhance=$(sbatch --parsable -J fa_enhance --array="$(tasks fa_enhance)" scripts/snellius_run.sh outputs/snellius/fa_enhance.txt)
sbatch -J fa_ctx --dependency=afterok:"$fa_enhance" --array="$(tasks fa_ctx)" scripts/snellius_run.sh outputs/snellius/fa_ctx.txt
