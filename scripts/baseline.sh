#!/bin/bash
# Run baseline methods from the paper.
#
# Baselines: SPICE
#
# Usage:
#   bash scripts/baseline.sh [spice]

set -e
cd /home/user

BASELINE=${1:-spice}

if [ "$BASELINE" == "spice" ]; then
    echo "=== Evaluating SPICE baseline on DOCENT coarse ==="
    python eval/evaluate_baseline.py --metric spice 2>&1 | tee /home/user/logs/spice_baseline.log
fi

echo "Baseline evaluation complete."
