#!/bin/bash
# Simple baseline: the gym's unigram-overlap baseline (baseline/overlap_coarse.py).
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=baseline_overlap
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
python3 baseline/overlap_coarse.py --output logs/overlap_coarse_outputs.jsonl > "$OUT/make_outputs.log" 2>&1
rt_agent_train_eval
rt_hidden_test
rt_end
