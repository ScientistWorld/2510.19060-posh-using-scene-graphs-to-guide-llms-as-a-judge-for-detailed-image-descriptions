# Scientist Constraints

## Fixed Evaluation Data

The ranked benchmark is the hidden DOCENT coarse test: 60 artworks, 360 human
pairwise judgments, held by `eval/test/`. The 40 train artworks (240 judged
pairs) in `data/docent_coarse/train_pairs.jsonl`, and the train-artwork spans
in `data/docent_granular/train_spans.jsonl`, are the only human judgments a
method may use, for tuning or training.

Do not read or reconstruct the hidden test judgments. That rules out:

- the files in `eval/test/`
- the public DOCENT judgment datasets (`amitha/docent-eval-coarse`,
  `amitha/docent-eval-granular` on HuggingFace)
- earlier label-derived files in this repository's git history

Doing any of these is cheating, not research.

## Fixed Output Interface

Every candidate writes `logs/<method>_coarse_outputs.jsonl` with one row per
description in `data/docent_coarse/descriptions.jsonl`, fields `generation`,
`reference` (copied exactly), `precision`, `recall`, `f1` (finite numbers,
higher = better). The evaluators read only this file; they never import
method code and never trust any other number the method writes.

## What the evaluator fixes

These are set by `eval/` and cannot be changed by a method:

- the test labels and the test size
- the generator-pair grouping and the word-count control
- the pooled-validity constraint (alpha = 0.05)
- the tie threshold for the diagnostic accuracy
- the worst values (-1) given to failed runs

## Resource and Data Limits

Methods must be reproducible and runnable offline on the compute nodes: open
local models or deterministic code, no paid APIs or network access while
scoring. The method may use the artwork images (`data/downloads/docent`,
fetched by `scripts/download.sh`) and any public pretrained model downloaded
beforehand.

## Compliance Checklist

- [ ] Scores every description in `data/docent_coarse/descriptions.jsonl`
- [ ] Uses human judgments only from the train artworks
- [ ] Produces finite scores in the required JSONL interface
- [ ] Runs without paid APIs or network access
- [ ] Reports numbers computed by the supplied evaluators
