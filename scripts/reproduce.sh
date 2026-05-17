#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user

set -e
cd /home/user

mkdir -p checkpoints/cache logs

echo "=== Running lightweight baseline ==="
bash scripts/baseline.sh overlap

echo "=== Running POSH method ==="
bash scripts/method.sh

echo "=== Full reproduction complete ==="
