#!/bin/bash
# Hidden test: scores every method on disk.
#
#   bash scripts/evaluate_test.sh        (no arguments)
#
# Scores every logs/*_coarse_outputs.jsonl plus every method named in
# scoring/scores_train.json (a named method without a valid file is scored as
# failed), against the gym-owned labels in eval/test/.
#
# OUTPUT CONTRACT: writes scoring/scores_test.json

set -e
cd /home/user

rm -f scoring/scores_test.json
mkdir -p logs scoring

if ! python3 -c "import numpy, scipy" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

echo "=== Writing scoring/scores_test.json ==="
python3 eval/test/evaluate.py
echo "=== Test-slice evaluation complete ==="
