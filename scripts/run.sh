#!/bin/bash
# Job script for POSH reproduction.
#
# This runs inside the compute container with:
#   - GPU(s) available
#   - Workspace mounted at /home/user
#   - All packages installed via setup.sh

set -e
cd /home/user

export PYTHONUNBUFFERED=1
export HF_HOME="/home/user/shared/models/hf"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf/transformers"
export TMPDIR="/dev/shm"

mkdir -p checkpoints/cache logs scoring

# Source setup.sh if wheels is empty
if [ -z "$(ls -A /home/user/wheels 2>/dev/null)" ]; then
    echo "=== Installing packages via setup.sh ==="
    bash /home/user/environment/setup.sh 2>&1 || echo "setup.sh FAILED"
fi

export PYTHONPATH="/home/user/wheels:$PYTHONPATH"

# Debug: check what we got
echo "=== Wheels check ==="
echo "count: $(ls /home/user/wheels 2>/dev/null | wc -l)"
python3 -c "import sys; print('PYTHONPATH:', sys.path)"

echo "=== POSH Coarse Evaluation on DOCENT ==="
python3 eval/evaluate_posh.py \
    --experiment coarse_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_coarse.log

echo "=== POSH Granular Evaluation on DOCENT ==="
python3 eval/evaluate_posh.py \
    --experiment granular_docent \
    --cache-dir checkpoints/cache \
    --gpu-memory-utilization 0.9 \
    --verbosity quiet \
    2>&1 | tee logs/posh_granular.log

echo "=== Generating scores.json ==="
python3 -c "
import json
import sys

# Read coarse results
coarse_results = {}
try:
    with open('logs/posh_coarse.log', 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                coarse_results = json.loads(line)
                break
except Exception as e:
    print(f'Warning: Could not read coarse results: {e}', file=sys.stderr)

# Read granular results
granular_results = {}
try:
    with open('logs/posh_granular.log', 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                granular_results = json.loads(line)
                break
except Exception as e:
    print(f'Warning: Could not read granular results: {e}', file=sys.stderr)

# Build scores.json matching reference.json format
scores = {
    'experiments': {
        'granular_docent': {
            'results': {
                'posh': {
                    'type': 'proposed',
                    'mistakes_f1': granular_results.get('mistakes_f1', 0.0),
                    'omissions_f1': granular_results.get('omissions_f1', 0.0),
                }
            }
        },
        'coarse_docent': {
            'results': {
                'posh': {
                    'type': 'proposed',
                    'mistakes_acc': coarse_results.get('mistakes_accuracy', 0.0),
                    'mistakes_spearman': coarse_results.get('mistakes_spearman', 0.0),
                    'mistakes_kendall': coarse_results.get('mistakes_kendall', 0.0),
                    'omissions_acc': coarse_results.get('omissions_accuracy', 0.0),
                    'omissions_spearman': coarse_results.get('omissions_spearman', 0.0),
                    'omissions_kendall': coarse_results.get('omissions_kendall', 0.0),
                    'overall_acc': coarse_results.get('overall_quality_accuracy', 0.0),
                    'overall_spearman': coarse_results.get('overall_quality_spearman', 0.0),
                    'overall_kendall': coarse_results.get('overall_quality_kendall', 0.0),
                }
            }
        }
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print('scores.json written successfully')
print(json.dumps(scores, indent=2))
"

echo "=== Full evaluation complete ==="
