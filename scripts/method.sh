#!/bin/bash
# Run the paper's proposed method (POSH) on every DOCENT coarse description.
#
#   bash scripts/method.sh
#
# Writes logs/posh_coarse_outputs.jsonl (one precision/recall/f1 triplet per
# description in data/docent_coarse/descriptions.jsonl) and scores it on the
# visible train artworks.

set -euo pipefail
cd /home/user

mkdir -p checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

echo "Running POSH on DOCENT coarse descriptions..."
POSH_MAX_ROWS=${POSH_MAX_ROWS:-all}
POSH_CACHE_DIR=${POSH_CACHE_DIR:-checkpoints/cache}

max_row_args=()
if [ "$POSH_MAX_ROWS" != "all" ] && [ "$POSH_MAX_ROWS" != "full" ] && [ "$POSH_MAX_ROWS" != "none" ]; then
    max_row_args=(--max-rows "$POSH_MAX_ROWS")
fi

python3 method/run_posh.py \
    --experiment coarse_docent \
    --output logs/posh_coarse_outputs.jsonl \
    --cache-dir "$POSH_CACHE_DIR" \
    --gpu-memory-utilization 0.9 \
    "${max_row_args[@]}" \
    --verbosity quiet \
    2>&1 | tee logs/posh_coarse.log

bash scripts/evaluate.sh

echo "POSH run complete."
