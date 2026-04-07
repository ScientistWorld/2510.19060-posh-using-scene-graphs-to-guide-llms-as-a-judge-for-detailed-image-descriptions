#!/bin/bash
# Job script for POSH reproduction.
#
# This runs inside the compute container with:
#   - GPU(s) available
#   - Workspace mounted at /home/user
#   - Python packages at /dev/shm/pylib (504GB tmpfs workaround for 64MB rootfs)

set -e
cd /home/user

# Use packages installed to /dev/shm/pylib (root fs is only 64MB)
export PYTHONPATH="/dev/shm/pylib:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HF_HOME="/dev/shm/pylib"
export TRANSFORMERS_CACHE="/dev/shm/pylib/transformers_cache"
export TMPDIR="/dev/shm"

mkdir -p checkpoints/cache logs scoring

echo "=== POSH Granular Evaluation on DOCENT ==="
python eval/evaluate_posh.py \
    --experiment granular_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_granular.log

echo "=== Granular evaluation complete ==="
