# Research Direction

## Research Problem

The gym focuses on automatic evaluation of detailed image descriptions. A
successful method should judge whether a generated description contains
incorrect details, misses important reference details, and is high quality
overall, in a way that agrees with human pairwise judgments.

## Allowed Direction

Scientists may develop any reproducible, reference-based scoring method that
takes a generated description and an expert reference as input and outputs
three comparable scores:

- `precision` for mistake severity
- `recall` for omission severity
- `f1` for overall quality

Methods can use lexical, syntactic, semantic, retrieval-based, learned, or
hybrid scoring strategies. Improvements should target better agreement with
human preferences on the fixed DOCENT coarse benchmark.

## Out of Bounds

- Changing the evaluation dataset or human labels
- Tuning on the held-out pairwise judgments
- Requiring paid APIs or network access during scoring
- Reporting official scores from a different output interface than the one
  consumed by the supplied evaluators
