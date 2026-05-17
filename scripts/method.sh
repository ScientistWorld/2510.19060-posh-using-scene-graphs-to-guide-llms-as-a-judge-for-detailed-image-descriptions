#!/bin/bash
# Run the paper's proposed method (POSH).
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail
cd /home/user

mkdir -p checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

echo "Running POSH method on DOCENT..."

python3 method/run_posh.py \
    --experiment coarse_docent \
    --output logs/posh_coarse_outputs.jsonl \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_coarse.log

bash scripts/evaluate.sh coarse_docent

echo "POSH evaluation complete."
