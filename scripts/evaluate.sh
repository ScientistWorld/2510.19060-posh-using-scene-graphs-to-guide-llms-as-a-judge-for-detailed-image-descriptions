#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates methods on the DOCENT benchmark and writes scores.json.
# It is self-contained and uses code in eval/.
#
# OUTPUT CONTRACT: writes scoring/scores.json
#
# Usage:
#   ./evaluate.sh <experiment> [options]
#     experiment: coarse_docent | granular_docent | all

set -e
cd /home/user

mkdir -p scoring

EXPERIMENT=${1:-all}

if [ "$EXPERIMENT" == "coarse_docent" ] || [ "$EXPERIMENT" == "all" ]; then
    echo "=== Evaluating on DOCENT coarse ==="
    python eval/evaluate_posh.py \
        --experiment coarse_docent \
        --cache-dir /home/user/checkpoints/cache \
        --gpu-memory-utilization 0.9 \
        --verbosity quiet \
        2>&1 | tee /home/user/logs/posh_coarse.log
fi

if [ "$EXPERIMENT" == "granular_docent" ] || [ "$EXPERIMENT" == "all" ]; then
    echo "=== Evaluating on DOCENT granular ==="
    python eval/evaluate_posh.py \
        --experiment granular_docent \
        --cache-dir /home/user/checkpoints/cache \
        --gpu-memory-utilization 0.9 \
        --verbosity quiet \
        2>&1 | tee /home/user/logs/posh_granular.log
fi

echo "=== Evaluation complete ==="
