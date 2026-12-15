#!/bin/bash
# Download every model the comparisons use into the shared scratch cache that the jobs read
# (scripts/snellius_run.sh). On the login node, from the repo root; run again if scratch was cleaned up.
export HF_HOME=/scratch-shared/$USER/hf
export HF_HUB_DISABLE_XET=1  # plain HTTP: Xet downloads fail with 404 for renamed repos (bert-base-cased -> google-bert/...)
.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download

for repo in [
    "bert-base-cased",  # LANG_ENCODERS in the notebook
    "m-polignano/bert_uncased_L-12_H-768_A-12_italian_alb3rt0",
    "GroNLP/bert-base-dutch-cased",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # context_encoder (embed)
    "unsloth/Meta-Llama-3.1-8B-bnb-4bit",  # llama, gen_llama, br_llama
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",  # qwen, br_qwen, enhance_context.py
]:
    print(snapshot_download(repo))
EOF
