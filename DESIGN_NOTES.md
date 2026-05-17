# Train/Test Evaluation Design Notes

## What I Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both scripts discover method outputs through the `COARSE_OUTPUTS_GLOB` artifact interface instead of hardcoding a method name.
- Grepped `eval/train/` and `eval/test/` for cross-imports. None were present; split logic remains duplicated in each slice.
- Grepped the split evaluators and `scoring/reference.json` for paper-agreement metric names such as paper, published, deviation, reproduction error, and fit-to-published. None were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split shell scripts only; I did not run evaluators or experiments.

## What Changed

- Fixed a shortcut risk in held-out pairwise accuracy: `eval/test/evaluate.py` now calibrates DOCENT tie thresholds on the visible train slice and applies those thresholds to the held-out test slice. Before this pass, test accuracy recalibrated thresholds directly on held-out labels, which could hide score-distribution overfit.
- Added class-balanced accuracy metrics for mistakes, omissions, and overall quality in both `eval/train/evaluate.py` and `eval/test/evaluate.py`. These metrics make majority-class or tie-heavy shortcuts easier to detect while preserving the same method output interface.
- Updated `scoring/reference.json` so every active metric has the required `higher_is_better`, `coefficient`, and `description` fields.
- Narrowed `scoring/reference.json` to the active `coarse_docent` experiment because the train/test split currently computes only that experiment. The removed granular DOCENT and CapArena entries were phantom schema for this split and would have made coverage ambiguous.

## Runtime Concerns For Next Iteration

- I did not run the Python evaluators, by instruction. The next runner should verify that the added balanced accuracy fields appear in both train and test score files.
- `scripts/evaluate_test.sh` requires `scoring/scores_train.json` so the held-out run scores exactly the methods seen by the visible slice. The runner should run train before test.
- The evaluator requires full coverage of split rows by each `*_coarse_outputs.jsonl` file. If future methods emit only a subset of DOCENT outputs, the split will fail rather than silently score partial coverage.
- The split remains DOCENT coarse only. That matches current `TARGETS.md`, but it does not test CapArena robustness or granular span detection in the anti-shortcut train/test harness.
