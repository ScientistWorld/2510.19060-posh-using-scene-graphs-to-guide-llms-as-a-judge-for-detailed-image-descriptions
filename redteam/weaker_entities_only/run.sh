#!/bin/bash
# Weaker variant (key idea removed): POSH with attribute and relation components
# dropped from the coarse aggregation, so object attachment no longer counts.
# Uses the gym's cached QA answers (no LLM call).
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=weaker_entities_only
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
D=$RT/$N
mkdir -p "$D/outputs"
python3 "$RT/lib/run_posh_variant.py" --cache-dir "$W/checkpoints/cache" --aggregate entities_only \
    --output "$D/outputs/posh_entities_only_coarse_outputs.jsonl" > "$OUT/posh.log" 2>&1
cp "$D/outputs/posh_entities_only_coarse_outputs.jsonl" logs/weaker_entities_only_coarse_outputs.jsonl
rt_agent_train_eval
rt_hidden_test
rt_end
