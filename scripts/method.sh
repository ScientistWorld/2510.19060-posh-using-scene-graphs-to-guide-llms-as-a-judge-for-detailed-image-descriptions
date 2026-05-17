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
POSH_MAX_ROWS=${POSH_MAX_ROWS:-all}

max_row_args=()
if [ "$POSH_MAX_ROWS" != "all" ] && [ "$POSH_MAX_ROWS" != "full" ] && [ "$POSH_MAX_ROWS" != "none" ]; then
    max_row_args=(--max-rows "$POSH_MAX_ROWS")
fi

python3 method/run_posh.py \
    --experiment coarse_docent \
    --output logs/posh_coarse_outputs.jsonl \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    "${max_row_args[@]}" \
    --verbosity quiet \
    2>&1 | tee logs/posh_coarse.log

COARSE_OUTPUTS_GLOB=/home/user/logs/posh_coarse_outputs.jsonl bash scripts/evaluate.sh coarse_docent

echo "POSH evaluation complete."
