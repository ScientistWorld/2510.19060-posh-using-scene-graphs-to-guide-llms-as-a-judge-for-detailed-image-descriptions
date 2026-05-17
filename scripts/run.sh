#!/bin/bash
# Job script for POSH reproduction.
#
# This runs inside the compute container with:
#   - GPU(s) available
#   - Workspace mounted at /home/user
#   - All packages pre-installed in /home/user/wheels via login-node setup

set -e
cd /home/user

export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/shared/models/hf"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf/transformers"
export TMPDIR="/dev/shm"

mkdir -p checkpoints/cache logs scoring
export PYTHONPATH="/home/user/method:${PYTHONPATH:-}"

bash scripts/method.sh

echo "=== Full evaluation complete ==="
# Updated: Sun May 17 00:54:10 UTC 2026
