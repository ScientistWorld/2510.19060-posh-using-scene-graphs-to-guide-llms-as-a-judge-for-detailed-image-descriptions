#!/bin/bash
# Run baseline methods from the paper.
#
# Baselines: simple BLEU-like word-overlap baseline
#
# Usage:
#   bash scripts/baseline.sh [bleu]

set -e
cd /home/user

BASELINE=${1:-bleu}

if [ "$BASELINE" == "bleu" ]; then
    echo "=== Evaluating BLEU-like baseline on DOCENT coarse ==="
    mkdir -p /home/user/logs
    if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
        export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
    fi
    python3 eval/evaluate_baseline.py --metric bleu 2>&1 | tee /home/user/logs/bleu_baseline.log
else
    echo "Unknown baseline: $BASELINE" >&2
    exit 2
fi

echo "Baseline evaluation complete."
