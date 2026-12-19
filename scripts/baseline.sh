#!/bin/bash
# Run gym baselines; each writes logs/<name>_coarse_outputs.jsonl.
#
#   bash scripts/baseline.sh overlap        # unigram overlap (CPU, seconds)
#   bash scripts/baseline.sh direct_judge   # plain Qwen3-14B LLM-as-a-Judge, no rubric (GPU)
#   bash scripts/baseline.sh all

set -e
cd /home/user
mkdir -p logs

if ! python3 -c "import numpy, scipy" >/dev/null 2>&1 && [ -d /home/user/wheels ]; then
    export PYTHONPATH="/home/user/wheels:${PYTHONPATH:-}"
fi

BASELINE=${1:-overlap}

run_overlap() {
    echo "=== Running unigram-overlap baseline ==="
    python3 baseline/overlap_coarse.py --output logs/overlap_coarse_outputs.jsonl 2>&1 | tee logs/overlap_baseline.log
}

run_direct_judge() {
    echo "=== Running plain LLM-as-a-Judge baseline (Qwen3-14B) ==="
    python3 baseline/direct_judge.py --output logs/direct_judge_coarse_outputs.jsonl 2>&1 | tee logs/direct_judge_baseline.log
}

case "$BASELINE" in
    overlap|bleu) run_overlap ;;
    direct_judge) run_direct_judge ;;
    all) run_overlap; run_direct_judge ;;
    *) echo "Unknown baseline: $BASELINE" >&2; exit 2 ;;
esac

bash scripts/evaluate.sh
echo "Baseline evaluation complete."
