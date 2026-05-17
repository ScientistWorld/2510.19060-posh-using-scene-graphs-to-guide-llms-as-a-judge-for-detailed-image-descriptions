# Scientist Constraints

## Fixed Evaluation Data

The scored benchmark is the provided DOCENT coarse test set:
`/home/user/data/downloads/docent-eval-coarse/` after `scripts/download.sh`.
This workspace may also contain a local cache at
`/home/user/data/docent-eval-coarse/`.

The 600 coarse pairwise judgments are held out for evaluation. They must not be
used for prompt tuning, model selection, or any method-development optimization.
The official full-set evaluator follows the paper's metric-reporting protocol
for tie thresholds: thresholds are inferred from the gold tie rate only when
converting continuous score differences into accuracy labels. The rank
correlation metrics do not use this threshold.

## Fixed Output Interface

Every candidate method must produce a JSONL artifact with one row per scored
`(generation, reference)` pair and these fields:

- `generation`
- `reference`
- `precision`
- `recall`
- `f1`

Higher values must consistently mean better quality. `scripts/evaluate.sh`,
`scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` read this artifact
without importing candidate-method code.

## Resource and Data Limits

Scientists may change the metric implementation, but they must not change the
human labels, add external evaluation judgments, or evaluate on a different
test set when reporting the official score.

Closed or paid APIs are out of scope for scored submissions because the gym must
remain reproducible. Open local models or deterministic non-model methods are
allowed if they respect the output interface and data rules.

## Compliance Checklist

- [ ] Uses the fixed DOCENT coarse evaluation set
- [ ] Does not tune on held-out pairwise judgments
- [ ] Produces the required JSONL score artifact
- [ ] Does not require paid APIs or network access during evaluation
- [ ] Evaluation runs on all 600 DOCENT coarse pairwise judgments
- [ ] Accuracy, balanced accuracy, Spearman, and Kendall metrics are computed by the supplied evaluator
