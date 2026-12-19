#!/bin/bash
# Reproduce the gym end to end: baselines, the paper's method, then the
# visible-train and hidden-test evaluations.
#
# Assumes the container is built and scripts/download.sh has been run.

set -e
cd /home/user
mkdir -p checkpoints/cache logs

echo "=== Running baselines ==="
bash scripts/baseline.sh all

echo "=== Running POSH method ==="
bash scripts/method.sh

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
echo "=== Full reproduction complete ==="
