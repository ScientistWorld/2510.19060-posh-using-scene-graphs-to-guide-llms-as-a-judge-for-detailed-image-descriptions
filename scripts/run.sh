#!/bin/bash
# Job script for train/test evaluation scoring.

set -euo pipefail
cd /home/user

export PYTHONUNBUFFERED=1

mkdir -p logs scoring

bash scripts/evaluate_train.sh all
bash scripts/evaluate_test.sh all

echo "=== Train/test evaluation complete ==="
