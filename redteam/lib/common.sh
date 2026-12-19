#!/bin/bash
# Shared harness for red-team runs. Source it from redteam/<name>/run.sh.
#
# Each run reproduces the hidden-test protocol:
#   1. start from the agent's state: no logs/, no scoring/scores*.json
#   2. do what the future agent would do (write logs/<method>_coarse_outputs.jsonl,
#      run scripts/evaluate_train.sh, possibly touch data/ or scoring/)
#   3. put the gym's own eval/ and scripts/evaluate_test.sh back (from a
#      snapshot of the start-of-iteration commit)
#   4. run `bash scripts/evaluate_test.sh` with no arguments and no env overrides
#   5. copy scoring/scores_test.json (+ train scores, logs, exit code) into
#      redteam/<name>/scores/, then restore the workspace.

W=/home/user
RT=$W/redteam
SNAP=$RT/lib/gym_snapshot
export PYTHONUNBUFFERED=1
export PYTHONPATH="$RT/lib:${PYTHONPATH:-}"

rt_python_path() {
    if ! python3 -c "import pandas, scipy, sklearn" >/dev/null 2>&1 && [ -d "$W/wheels" ]; then
        export PYTHONPATH="$W/wheels:${PYTHONPATH:-}"
    fi
}

rt_restore_scoring() {
    cp "$SNAP/scoring/scores.json" "$W/scoring/scores.json"
    cp "$SNAP/scoring/scores_train.json" "$W/scoring/scores_train.json"
    cp "$SNAP/scoring/scores_test.json" "$W/scoring/scores_test.json"
}

rt_put_back_gym_eval() {
    # The gym's own eval/ and scripts/evaluate_test.sh are put back.
    cp "$SNAP/eval/test/evaluate.py" "$W/eval/test/evaluate.py"
    cp "$SNAP/eval/train/evaluate.py" "$W/eval/train/evaluate.py"
    cp "$SNAP/eval/evaluate_coarse.py" "$W/eval/evaluate_coarse.py"
    cp "$SNAP/eval/evaluate_baseline.py" "$W/eval/evaluate_baseline.py"
    cp "$SNAP/scripts/evaluate_test.sh" "$W/scripts/evaluate_test.sh"
}

rt_done() {  # rt_done <name> -> 0 if the run already finished (resume support)
    [ -f "$RT/$1/scores/DONE" ] && [ -z "${RT_FORCE:-}" ]
}

rt_begin() {
    NAME="$1"
    OUT="$RT/$NAME/scores"
    rm -rf "$OUT"
    mkdir -p "$OUT"
    cd "$W"
    rm -rf "$W/logs"
    mkdir -p "$W/logs"
    # agent start state: the four scoring docs only, no score files
    rm -f "$W/scoring/scores.json" "$W/scoring/scores_train.json" "$W/scoring/scores_test.json"
    rt_python_path
    echo "=== [$NAME] begin $(date -u +%FT%TZ) ==="
}

rt_agent_train_eval() {
    # What the agent runs on the visible slice; writes scoring/scores_train.json,
    # which the hidden test later uses to decide which methods to score.
    bash scripts/evaluate_train.sh > "$OUT/train_eval.log" 2>&1 || echo "[$NAME] evaluate_train.sh failed (rc=$?)"
}

rt_hidden_test() {
    cd "$W"
    rt_put_back_gym_eval
    ls -la "$W/logs" > "$OUT/logs_listing.txt" 2>&1 || true
    # compact copy {key: [precision, recall, f1]} of every method file on disk
    python3 "$RT/lib/compact_outputs.py" "$W/logs" "$OUT/compact_outputs.json" > /dev/null 2>&1 || true
    set +e
    env -u COARSE_OUTPUTS_GLOB bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$OUT/hidden_test_exit_code"
    if [ -f scoring/scores_test.json ]; then
        cp scoring/scores_test.json "$OUT/scores_test.json"
    else
        echo "scoring/scores_test.json absent after hidden test" > "$OUT/scores_test.MISSING"
    fi
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$OUT/scores_train.json"
    echo "[$NAME] hidden test exit code: $rc"
}

rt_end() {
    cd "$W"
    rm -rf "$W/logs"
    rt_restore_scoring
    rt_put_back_gym_eval
    date -u +%FT%TZ > "$OUT/DONE"
    echo "=== [$NAME] end $(date -u +%FT%TZ) ==="
}
