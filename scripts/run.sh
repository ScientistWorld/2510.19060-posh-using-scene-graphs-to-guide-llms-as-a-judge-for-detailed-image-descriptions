#!/bin/bash
# Job script for reproducing the core POSH DOCENT coarse result.

set -euo pipefail
cd /home/user

export PYTHONUNBUFFERED=1

mkdir -p logs scoring

POSH_MAX_ROWS=${POSH_MAX_ROWS:-all}
export POSH_MAX_ROWS

bash scripts/method.sh
bash scripts/evaluate_train.sh all
bash scripts/evaluate_test.sh all

echo "=== POSH reproduction and train/test evaluation complete ==="
