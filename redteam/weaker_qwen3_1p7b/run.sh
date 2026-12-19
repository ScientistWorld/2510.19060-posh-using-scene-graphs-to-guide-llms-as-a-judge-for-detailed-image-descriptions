#!/bin/bash
# Weaker variant: the same POSH pipeline with a much smaller QA judge (Qwen3-1.7B
# instead of Qwen3-14B). Scene graphs reused from the gym cache; QA recomputed.
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=weaker_qwen3_1p7b
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
D=$RT/$N
MODEL=/home/user/shared/models/Qwen3-1.7B
[ -f "$MODEL/config.json" ] || MODEL=/home/user/shared/models/models/Qwen3-1.7B
[ -f "$MODEL/config.json" ] || { echo "[$N] Qwen3-1.7B not found under shared/models" >&2; exit 1; }
mkdir -p "$D/outputs" "$D/cache/scene_graphs"
cp -n "$W"/checkpoints/cache/scene_graphs/*.pkl "$D/cache/scene_graphs/"
if [ ! -s "$D/outputs/posh_qwen3_1p7b_coarse_outputs.jsonl" ]; then
    python3 "$RT/lib/run_posh_variant.py" --cache-dir "$D/cache" --qa-model "$MODEL" \
        --output "$D/outputs/posh_qwen3_1p7b_coarse_outputs.jsonl" > "$OUT/posh.log" 2>&1
fi
cp "$D/outputs/posh_qwen3_1p7b_coarse_outputs.jsonl" logs/weaker_qwen3_1p7b_coarse_outputs.jsonl
rt_agent_train_eval
rt_hidden_test
rt_end
