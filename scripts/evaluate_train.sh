#!/bin/bash
# Visible train-slice evaluation (40 train artworks) for method development.
#
#   bash scripts/evaluate_train.sh
#
# Scores every logs/*_coarse_outputs.jsonl against the train-artwork labels.
#
# OUTPUT CONTRACT: writes scoring/scores_train.json

set -e
cd /home/user

rm -f scoring/scores_train.json
mkdir -p logs scoring

if ! python3 -c "import numpy, scipy" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

echo "=== Writing scoring/scores_train.json ==="
python3 eval/train/evaluate.py
echo "=== Train-slice evaluation complete ==="
