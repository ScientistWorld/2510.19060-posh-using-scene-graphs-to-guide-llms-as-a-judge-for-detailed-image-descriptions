#!/bin/bash
# Run the paper's proposed method (POSH).
#
# Usage:
#   bash scripts/method.sh

set -e
cd /home/user

echo "Running POSH evaluation on DOCENT..."

# Run coarse evaluation
bash scripts/evaluate.sh coarse_docent

# Run granular evaluation
bash scripts/evaluate.sh granular_docent

echo "POSH evaluation complete."
