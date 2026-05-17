#!/bin/bash
# Visible train-slice evaluation for future method development.
#
# Mirrors scripts/evaluate.sh:
#   ./evaluate_train.sh <experiment>
#     experiment: coarse_docent | all
#
# OUTPUT CONTRACT: writes scoring/scores_train.json

set -e
cd /home/user

mkdir -p logs scoring checkpoints/cache

if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

EXPERIMENT=${1:-all}
COARSE_OUTPUTS_GLOB=${COARSE_OUTPUTS_GLOB:-/home/user/logs/*_coarse_outputs.jsonl}

echo "=== Writing scoring/scores_train.json ==="
python3 eval/train/evaluate.py \
    --experiment "$EXPERIMENT" \
    --coarse-outputs "$COARSE_OUTPUTS_GLOB" \
    --output scoring/scores_train.json

echo "=== Train-slice evaluation complete ==="
