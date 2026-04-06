#!/bin/bash
# Job script for POSH reproduction.
#
# This runs inside the compute container with:
#   - GPU(s) available
#   - Workspace mounted at /home/user

set -e
cd /home/user

mkdir -p checkpoints/cache logs scoring

echo "=== POSH Granular Evaluation on DOCENT ==="
python eval/evaluate_posh.py \
    --experiment granular_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_granular.log

echo "=== Granular evaluation complete ==="
