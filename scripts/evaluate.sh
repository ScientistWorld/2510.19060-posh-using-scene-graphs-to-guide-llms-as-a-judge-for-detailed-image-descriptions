#!/bin/bash
# Standard evaluation on the visible data: scores every
# logs/*_coarse_outputs.jsonl on the 40 train artworks (the only DOCENT labels
# a method may see) and writes scoring/scores.json. Same numbers as
# scripts/evaluate_train.sh; the hidden test is scripts/evaluate_test.sh.
#
# OUTPUT CONTRACT: writes scoring/scores.json

set -e
cd /home/user

mkdir -p logs scoring

if ! python3 -c "import numpy, scipy" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

echo "=== Writing scoring/scores.json (visible train artworks) ==="
python3 eval/train/evaluate.py --output scoring/scores.json
echo "=== Evaluation complete ==="
