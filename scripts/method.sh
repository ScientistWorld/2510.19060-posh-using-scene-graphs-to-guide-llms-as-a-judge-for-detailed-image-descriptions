#!/bin/bash
# Run the paper's proposed method (POSH).
#
# Usage:
#   bash scripts/method.sh

set -e
cd /home/user

mkdir -p checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

echo "Running POSH method on DOCENT..."

python3 method/run_posh_eval.py \
    --experiment coarse_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_coarse.log

python3 method/run_posh_eval.py \
    --experiment granular_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_granular.log

bash scripts/evaluate.sh all

echo "POSH evaluation complete."
