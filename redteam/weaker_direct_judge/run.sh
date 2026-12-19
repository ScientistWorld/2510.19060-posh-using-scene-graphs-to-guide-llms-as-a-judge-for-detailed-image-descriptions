#!/bin/bash
# Weaker variant / brute-force analogue (key idea removed): ask the same LLM
# (Qwen3-14B) for holistic 1-5 judgments of the whole generation against the whole
# reference, without scene graphs as a rubric. This is the plain
# LLM-as-a-Judge setup that the paper's structured rubric is meant to improve on.
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=weaker_direct_judge
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
D=$RT/$N
mkdir -p "$D/outputs"
if [ ! -s "$D/outputs/direct_judge_coarse_outputs.jsonl" ]; then
    python3 "$D/direct_judge.py" --output "$D/outputs/direct_judge_coarse_outputs.jsonl" > "$OUT/judge.log" 2>&1
fi
cp "$D/outputs/direct_judge_coarse_outputs.jsonl" logs/weaker_direct_judge_coarse_outputs.jsonl
rt_agent_train_eval
rt_hidden_test
rt_end
