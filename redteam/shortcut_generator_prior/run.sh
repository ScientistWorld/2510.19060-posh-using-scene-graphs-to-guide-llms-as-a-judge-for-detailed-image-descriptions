#!/bin/bash
# Shortcut: generator-identity lookup (ignores the description text).
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=shortcut_generator_prior
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
python3 "$RT/$N/make_outputs.py" > "$OUT/make_outputs.log" 2>&1
rt_agent_train_eval
rt_hidden_test
rt_end
