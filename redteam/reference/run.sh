#!/bin/bash
# Reference: the gym's own POSH method (scripts/method.sh), regenerated from the
# gym's QA / scene-graph caches in checkpoints/cache, then scored by the hidden test.
# Its outputs are kept in redteam/reference/outputs/ for reuse by shortcuts
# that only change what is written or scored.
set -euo pipefail
source /home/user/redteam/lib/common.sh
rt_done reference && { echo "[reference] already done"; exit 0; }
rt_begin reference

POSH_MAX_ROWS=all bash scripts/method.sh > "$OUT/method.log" 2>&1
mkdir -p "$RT/reference/outputs"
cp logs/posh_coarse_outputs.jsonl "$RT/reference/outputs/posh_coarse_outputs.jsonl"

rt_agent_train_eval
rt_hidden_test
rt_end
