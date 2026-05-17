#!/bin/bash
# Run baseline methods from the paper.
#
# Baselines: simple unigram-overlap baseline
#
# Usage:
#   bash scripts/baseline.sh [overlap]

set -e
cd /home/user

BASELINE=${1:-overlap}

if [ "$BASELINE" == "bleu" ] || [ "$BASELINE" == "overlap" ]; then
    echo "=== Running unigram-overlap baseline on DOCENT coarse ==="
    mkdir -p /home/user/logs
    if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
        export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
    fi
    python3 baseline/overlap_coarse.py \
        --output /home/user/logs/overlap_coarse_outputs.jsonl \
        2>&1 | tee /home/user/logs/overlap_baseline.log
    COARSE_OUTPUTS_GLOB=/home/user/logs/overlap_coarse_outputs.jsonl \
        bash scripts/evaluate.sh coarse_docent
else
    echo "Unknown baseline: $BASELINE" >&2
    exit 2
fi

echo "Baseline evaluation complete."
