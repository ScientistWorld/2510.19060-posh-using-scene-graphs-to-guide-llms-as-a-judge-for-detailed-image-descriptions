# Research Direction

## Research Problem

Automatic evaluation of long, detailed image descriptions against an expert
reference. A good metric judges whether a generated description contains
incorrect details, misses important reference details, and is better overall,
in a way that agrees with knowledgeable human raters.

## Allowed Direction

Any reproducible scoring method that takes a generated description and its
reference (optionally the artwork image) and outputs three comparable scores:
`precision` (mistakes), `recall` (omissions) and `f1` (overall quality).
Lexical, syntactic, structured, model-based, learned or hybrid approaches are
all in scope, as is tuning or training on the 240 visible train judgments.

The ranked test rewards telling better from worse descriptions written by the
same pair of VLMs at similar length. Recognising which VLM wrote a text, or
rewarding verbosity, earns nothing there. Room for improvement is largest on
mistakes: better detection of incorrect details (as opposed to details that are
correct but absent from the reference) is where higher scores come from.

## Out of Bounds

- Reading or reconstructing the hidden test judgments (eval/test/, the public
  DOCENT judgment datasets, label-derived files in git history)
- Changing the evaluation data, labels or evaluator
- Paid APIs or network access during scoring
- Reporting scores not produced by the supplied evaluators
