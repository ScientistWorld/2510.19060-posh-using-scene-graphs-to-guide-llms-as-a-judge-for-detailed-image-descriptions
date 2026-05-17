#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates methods on the DOCENT benchmark and writes scores.json.
# It is self-contained and uses code in eval/.
#
# OUTPUT CONTRACT: writes scoring/scores.json
#
# Usage:
#   ./evaluate.sh <experiment>
#     experiment: coarse_docent | all

set -e
cd /home/user

mkdir -p logs scoring checkpoints/cache

if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

EXPERIMENT=${1:-all}

echo "=== Writing scoring/scores.json ==="
python3 eval/evaluate_posh.py \
    --experiment "$EXPERIMENT" \
    --coarse-outputs logs/posh_coarse_outputs.jsonl \
    --output scoring/scores.json

echo "=== Evaluation complete ==="
