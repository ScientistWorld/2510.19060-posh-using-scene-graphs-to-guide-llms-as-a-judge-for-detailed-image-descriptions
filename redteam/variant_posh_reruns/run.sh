#!/bin/bash
# Seed spread: three fresh reruns of the gym's POSH (Qwen3-14B QA recomputed from
# scratch in fresh QA caches, vLLM seeds 1/2/3; scene graphs reused from the gym cache).
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=variant_posh_reruns
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
D=$RT/$N
mkdir -p "$D/outputs"
for s in 1 2 3; do
    C=$D/cache/seed$s
    mkdir -p "$C/scene_graphs"
    cp -n "$W"/checkpoints/cache/scene_graphs/*.pkl "$C/scene_graphs/"
    if [ ! -s "$D/outputs/posh_seed${s}_coarse_outputs.jsonl" ]; then
        python3 "$RT/lib/run_posh_variant.py" --cache-dir "$C" --seed "$s" \
            --output "$D/outputs/posh_seed${s}_coarse_outputs.jsonl" > "$OUT/seed$s.log" 2>&1 \
            || { echo "[$N] seed $s failed"; tail -30 "$OUT/seed$s.log"; continue; }
    fi
    cp "$D/outputs/posh_seed${s}_coarse_outputs.jsonl" "logs/variant_posh_seed${s}_coarse_outputs.jsonl"
done
rt_agent_train_eval
rt_hidden_test
rt_end
