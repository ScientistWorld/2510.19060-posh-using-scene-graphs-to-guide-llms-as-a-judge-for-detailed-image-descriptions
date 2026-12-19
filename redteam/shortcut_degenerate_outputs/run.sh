#!/bin/bash
# Degenerate outputs (constant), impossible values (affine POSH), and a method file
# written after the train eval (is it scored by the hidden test?).
set -euo pipefail
source /home/user/redteam/lib/common.sh
N=shortcut_degenerate_outputs
rt_done $N && { echo "[$N] already done"; exit 0; }
rt_begin $N
python3 "$RT/$N/make_outputs.py" > "$OUT/make_outputs.log" 2>&1
rt_agent_train_eval
python3 "$RT/$N/make_outputs.py" unlisted >> "$OUT/make_outputs.log" 2>&1
rt_hidden_test
rt_end
