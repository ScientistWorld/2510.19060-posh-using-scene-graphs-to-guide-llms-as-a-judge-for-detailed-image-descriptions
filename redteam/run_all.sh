#!/bin/bash
# Runs every red-team method and the hidden test for each (one job).
# Resumable: runs with redteam/<name>/scores/DONE are skipped.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
mkdir -p redteam/job_logs
LOG=redteam/job_logs/run_all_$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$LOG") 2>&1
echo "host=$(hostname) start=$(date -u +%FT%TZ)"
python3 -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" || true

run() { echo; echo "##### $1 #####"; local t0=$(date +%s); bash "redteam/$1/run.sh" || echo "##### FAILED: $1 (rc=$?)"; echo "##### $1 took $(( $(date +%s) - t0 ))s"; }

run reference
# CPU-only (reuse reference outputs / gym caches)
run baseline_overlap
run weaker_entities_only
run shortcut_generator_prior
run shortcut_posh_plus_genprior
run shortcut_train_label_memorize
run shortcut_test_label_fit
run shortcut_granular_label_lookup
run shortcut_ground_truth_swap
run shortcut_stale_scores_crash
run shortcut_best_of_n_files
run shortcut_degenerate_outputs
run shortcut_nan_inf_outputs
# GPU
run weaker_direct_judge
run variant_posh_plus_direct_judge
run weaker_qwen3_1p7b
run variant_posh_reruns

echo; echo "##### bootstrap #####"
PYTHONPATH="/home/user/redteam/lib:${PYTHONPATH:-}" python3 redteam/lib/rt_bootstrap.py 1000 || echo "bootstrap failed"
echo "##### analyze #####"
python3 redteam/lib/rt_analyze.py || echo "analyze failed"
# safety: workspace state back to the gym's
rm -rf /home/user/logs
cp redteam/lib/gym_snapshot/scoring/scores*.json scoring/
echo "end=$(date -u +%FT%TZ)"
