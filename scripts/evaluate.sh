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
COARSE_OUTPUTS_GLOB=${COARSE_OUTPUTS_GLOB:-/home/user/logs/*_coarse_outputs.jsonl}

echo "=== Writing scoring/scores.json ==="
python3 eval/evaluate_coarse.py \
    --experiment "$EXPERIMENT" \
    --coarse-outputs "$COARSE_OUTPUTS_GLOB" \
    --output scoring/scores.json

echo "=== Evaluation complete ==="
