#!/bin/bash
# Job script: reproduce the reference end to end and score it.
#
#   1. POSH (the paper's method, Qwen3-14B QA) on every DOCENT coarse description,
#      alone on the GPU
#   2. the gym baselines (unigram overlap; plain Qwen3-14B LLM-as-a-Judge)
#   3. with RUN_HARDENING=1 (off by default; set it to replay the hardening
#      study): the Qwen3-32B variants and every shortcut through the
#      hidden-test protocol (hardening/run_all.sh)
#   4. scoring/scores_train.json, scores_test.json and scores.json regenerated
#      from the reference outputs alone
#
# Each stage skips work whose output already exists (resume after a killed job).

set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
mkdir -p logs scoring hardening/outputs hardening/results/job_logs

RUN_HARDENING=${RUN_HARDENING:-0}
OUTS=hardening/outputs

echo "=== GPU check ==="
nvidia-smi -L || true
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
[ "$NGPU" -ge 1 ] || NGPU=1

# 1. reference
if [ ! -s "$OUTS/posh_coarse_outputs.jsonl" ]; then
    echo "=== [$(date -u +%T)] POSH reference (Qwen3-14B) ==="
    bash scripts/method.sh
    cp logs/posh_coarse_outputs.jsonl "$OUTS/posh_coarse_outputs.jsonl"
fi

# 2. baselines
if [ ! -s "$OUTS/overlap_coarse_outputs.jsonl" ]; then
    bash scripts/baseline.sh overlap
    cp logs/overlap_coarse_outputs.jsonl "$OUTS/"
fi
if [ ! -s "$OUTS/direct_judge_coarse_outputs.jsonl" ]; then
    echo "=== [$(date -u +%T)] plain LLM-as-a-Judge baseline ==="
    bash scripts/baseline.sh direct_judge
    cp logs/direct_judge_coarse_outputs.jsonl "$OUTS/"
fi

# 3. hardening: larger-judge variants, then the CPU shortcut/variant runs
if [ "$RUN_HARDENING" = "1" ]; then
    if [ -f checkpoints/Qwen3-32B/config.json ]; then
        TP=$(( NGPU >= 2 ? 2 : 1 ))
        if [ ! -s "$OUTS/posh_qwen3_32b_coarse_outputs.jsonl" ]; then
            echo "=== [$(date -u +%T)] POSH with Qwen3-32B QA (TP=$TP) ==="
            mkdir -p hardening/cache_qwen3_32b/scene_graphs
            cp -n checkpoints/cache/scene_graphs/*.pkl hardening/cache_qwen3_32b/scene_graphs/ || true
            run32() {
                PYTHONPATH="/home/user/method:${PYTHONPATH:-}" python3 method/run_posh.py --experiment coarse_docent \
                    --qa-model /home/user/checkpoints/Qwen3-32B --tensor-parallel-size "$1" \
                    --gpu-memory-utilization "$2" --cache-dir hardening/cache_qwen3_32b \
                    --output "$OUTS/posh_qwen3_32b_coarse_outputs.jsonl" --verbosity quiet
            }
            run32 "$TP" 0.9 > logs/posh_qwen3_32b.log 2>&1 || {
                echo "POSH-32B failed with TP=$TP"; tail -40 logs/posh_qwen3_32b.log
                if [ "$TP" = "2" ]; then
                    run32 1 0.95 > logs/posh_qwen3_32b_tp1.log 2>&1 || { echo "POSH-32B TP=1 failed"; tail -40 logs/posh_qwen3_32b_tp1.log; }
                fi
            }
        fi
        if [ ! -s "$OUTS/direct_judge_qwen3_32b_coarse_outputs.jsonl" ]; then
            echo "=== [$(date -u +%T)] plain LLM-as-a-Judge with Qwen3-32B (TP=$TP) ==="
            python3 baseline/direct_judge.py --model /home/user/checkpoints/Qwen3-32B --tensor-parallel-size "$TP" \
                --gpu-memory-utilization 0.92 --output "$OUTS/direct_judge_qwen3_32b_coarse_outputs.jsonl" \
                > logs/direct_judge_qwen3_32b.log 2>&1 || { echo "32B judge failed"; tail -40 logs/direct_judge_qwen3_32b.log; }
        fi
    else
        echo "checkpoints/Qwen3-32B missing (DOWNLOAD_VARIANT_MODELS=1 bash scripts/download.sh); skipping 32B variants"
    fi
    cp logs/*.log hardening/results/job_logs/ 2>/dev/null || true
    echo "=== [$(date -u +%T)] hidden-test protocol runs ==="
    bash hardening/run_all.sh
fi

# 4. official scores from the reference alone (the hardening harness restores
#    the workspace snapshot, which may remove logs/)
mkdir -p logs
rm -f logs/*_coarse_outputs.jsonl
cp "$OUTS/posh_coarse_outputs.jsonl" logs/posh_coarse_outputs.jsonl
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
echo "=== [$(date -u +%T)] reproduction and train/test evaluation complete ==="
