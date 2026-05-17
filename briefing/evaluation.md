# Evaluation Protocol

## Current Runnable Target

The packaged benchmark evaluates automatic metrics for detailed image
description on DOCENT coarse pairwise judgments. A candidate method must write
one numeric score triplet per unique `(generation, reference)` pair:

- `precision`: higher means fewer incorrect details in the generation
- `recall`: higher means fewer missing details relative to the reference
- `f1`: higher means better overall quality

The standard artifact is a JSONL file such as
`logs/<method>_coarse_outputs.jsonl`, where each row contains:

- `generation`
- `reference`
- `precision`
- `recall`
- `f1`

## DOCENT Coarse Metrics

The evaluator compares score differences for each judged pair against human
pairwise preferences from art-history annotators. It reports three dimensions:

- **Mistakes**: judged with the `precision` score
- **Omissions**: judged with the `recall` score
- **Overall quality**: judged with the `f1` score

For each dimension, the evaluator reports:

- **Accuracy**: percentage of pairs where the method chooses the same winner,
  loser, or tie as the human label
- **Balanced accuracy**: class-balanced winner/tie/loser accuracy, included to
  discourage tie-heavy or majority-class shortcuts
- **Spearman rho**: rank correlation between method score differences and human
  preference strengths
- **Kendall tau**: pair-ordering correlation between method score differences
  and human preference strengths

The current reproducible target is `coarse_docent`, covering 600 pairwise
judgments from DOCENT.

## Optional Extensions

Additional paper-reported evaluations exist for granular span localization and
transfer to a web-image benchmark. They are useful future extensions, but they
are not part of the current `scripts/evaluate.sh` scoring contract.
