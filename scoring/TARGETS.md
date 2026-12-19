# Evaluation Targets

All targets are computed by `eval/` from the method's per-description score
file; ranked on the hidden test (`bash scripts/evaluate_test.sh`), visible on
the train artworks (`bash scripts/evaluate_train.sh`).

## Primary (ranked): within-generator-pair, length-controlled agreement
Rank agreement between the method's score difference and the human preference,
inside each of the six generator-model pairs, controlling for the descriptions'
word-count difference, averaged over the pairs.
- **Metrics**: `mistakes_wg_spearman`, `omissions_wg_spearman`, `overall_wg_spearman`
  (coefficient 1.0 each); `mistakes_wg_kendall`, `omissions_wg_kendall`,
  `overall_wg_kendall` (coefficient 0.7 each)

## Constraint: pooled validity
Over all test pairs pooled (the paper's protocol), each dimension's Spearman
correlation must be positive and significant at alpha = 0.05; otherwise every
metric is set to its worst value (-1). Missing, unreadable, non-finite or
incomplete outputs are scored the same way.
- **Metrics**: `mistakes_spearman`, `omissions_spearman`, `overall_spearman`
  (gate only, coefficient 0)

## Diagnostics (unranked, paper protocol)
`mistakes_acc`, `omissions_acc`, `overall_acc` (pooled pairwise accuracy with
the gold-tie-rate threshold) and the pooled `*_kendall`, for comparison with
the paper's Table 3.
