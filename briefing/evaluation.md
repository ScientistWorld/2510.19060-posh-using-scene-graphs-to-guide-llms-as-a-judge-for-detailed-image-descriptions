# Evaluation Protocol

## Task interface

A candidate metric scores detailed artwork descriptions against an expert
reference. It must write one JSONL file `logs/<method>_coarse_outputs.jsonl`
with one row per description in `data/docent_coarse/descriptions.jsonl`
(400 descriptions: 160 from the 40 visible train artworks, 240 from the 60
hidden-test artworks):

- `generation`, `reference`: copied exactly from `descriptions.jsonl`
- `precision`: higher means fewer incorrect details in the generation
- `recall`: higher means fewer reference details missing from the generation
- `f1`: higher means better overall quality

Scores must be finite numbers. Only their order matters within each
comparison; their scale does not.

## Data the method may see

- `data/docent_coarse/descriptions.jsonl`: every description to score (texts only)
- `data/docent_coarse/train_pairs.jsonl`: human pairwise judgments for the 40
  train artworks (240 pairs: which of two descriptions has fewer mistakes,
  fewer omissions, better overall quality; 5-point scale)
- `data/docent_granular/train_spans.jsonl`: human-marked mistake and omission
  spans for the train artworks that have them

Each artwork has four descriptions, written by four different VLMs, and every
judged pair compares two of them on the same artwork. Train and test artworks
are disjoint, so no test description appears in any visible judgment.

## Ranked metrics (hidden test: 60 artworks, 360 pairs)

For each dimension (mistakes ← `precision`, omissions ← `recall`, overall
quality ← `f1`), the evaluator compares the method's score difference for each
judged pair with the human preference:

- `<dim>_wg_spearman` (coefficient 1.0) and `<dim>_wg_kendall` (coefficient 0.7):
  rank correlation computed **within each of the six generator-model pairs**,
  **controlling for the word-count difference** of the two descriptions
  (partial rank correlation), then averaged over the six pairs.

A score that only recognises which model wrote a description, or only counts
words, gets about 0 on these metrics. What counts is ranking descriptions of
similar provenance and length in the human order.

## Constraint

Under the standard pooled protocol (all test pairs together, no grouping) the
Spearman correlation of every dimension must be positive and significant at
α = 0.05. A method that fails it, or whose file is missing, unreadable,
non-finite or does not cover every test description, is scored as failed:
−1 on every metric.

## Unranked diagnostics

Reported for comparison with published numbers, not ranked:
`<dim>_acc` (pooled pairwise accuracy with the tie threshold set from the gold
tie rate), `<dim>_spearman` and `<dim>_kendall` (pooled correlations).

## Scripts

- `bash scripts/evaluate_train.sh` → `scoring/scores_train.json` (train artworks;
  `scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`)
- `bash scripts/evaluate_test.sh` → `scoring/scores_test.json` (hidden test; run
  by the gym, scores every `logs/*_coarse_outputs.jsonl` on disk)
