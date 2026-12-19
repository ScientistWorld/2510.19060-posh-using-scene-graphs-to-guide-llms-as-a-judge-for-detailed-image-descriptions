#!/bin/bash
# Held-out test-slice evaluation for final methods.
#
# Mirrors scripts/evaluate.sh:
#   ./evaluate_test.sh <experiment>
#     experiment: coarse_docent | all
#
# OUTPUT CONTRACT: writes scoring/scores_test.json

set -e
cd /home/user

mkdir -p logs scoring checkpoints/cache

if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

EXPERIMENT=${1:-all}
COARSE_OUTPUTS_GLOB=${COARSE_OUTPUTS_GLOB:-/home/user/logs/*_coarse_outputs.jsonl}

echo "=== Writing scoring/scores_test.json ==="
python3 eval/test/evaluate.py \
    --experiment "$EXPERIMENT" \
    --coarse-outputs "$COARSE_OUTPUTS_GLOB" \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json

echo "=== Test-slice evaluation complete ==="
