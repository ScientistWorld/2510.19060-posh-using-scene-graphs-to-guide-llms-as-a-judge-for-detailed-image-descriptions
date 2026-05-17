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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="/dev/shm"

mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

echo "=== GPU diagnostics ==="
nvidia-smi || true
python3 - <<'PY' || true
import torch
print("torch_cuda_available=", torch.cuda.is_available())
print("torch_cuda_device_count=", torch.cuda.device_count())
if torch.cuda.is_available():
    print("torch_cuda_device_name=", torch.cuda.get_device_name(0))
PY
echo "=== End GPU diagnostics ==="

export POSH_MAX_ROWS="${POSH_MAX_ROWS:-all}"
bash scripts/method.sh

echo "=== Full evaluation complete ==="
# Updated: Sun May 17 05:26:00 UTC 2026
