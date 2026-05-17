#!/bin/bash
# Job script for POSH reproduction.
#
# This runs inside the compute container with:
#   - GPU(s) available
#   - Workspace mounted at /home/user
#   - All packages pre-installed in /home/user/wheels via login-node setup

set -euo pipefail
cd /home/user

export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/checkpoints/hf_cache"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$HF_HOME/torch"
export TMPDIR="/dev/shm"

mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

bash scripts/method.sh

echo "=== Full evaluation complete ==="
# Updated: Sun May 17 00:54:10 UTC 2026
