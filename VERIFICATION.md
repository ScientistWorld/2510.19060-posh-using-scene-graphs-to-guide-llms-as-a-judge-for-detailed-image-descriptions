# Verification Report

## Initial Assessment

The workspace started at `core_claim` with a completed POSH DOCENT coarse
reproduction. The claimed milestone was justified: the method implementation
matches the paper's algorithmic structure, evaluation reads cached method
outputs rather than importing method code, and the full DOCENT coarse scores
closely reproduce the paper's reported Table 3 results.

## Issues Found

- Minor: `briefing/evaluation.md`, `scoring/CONSTRAINTS.md`, and
  `scoring/DIRECTION.md` exposed method details that should not appear in
  method-agnostic or method-safe files for from-scratch scientists.
- Minor: `scoring/reference.json` assigned nonzero coefficients to balanced
  accuracy metrics, but the full `scripts/evaluate.sh` path did not emit those
  metrics in `scoring/scores.json`.

## Fixes Applied

- Rewrote the affected documentation to describe only the problem, output
  interface, fixed data, constraints, and allowed research direction.
- Added balanced accuracy computation to the full DOCENT coarse evaluator and
  regenerated `scoring/scores.json`.
- Clarified in `scoring/reference.json` that balanced accuracy is a
  reproduction-added anti-shortcut metric rather than a paper-reported value.
- Generalized the full DOCENT coarse evaluator to discover method artifacts by
  filename, infer method names, and enforce full coverage by default.
- Added a simple overlap baseline that writes the same JSONL artifact contract;
  `scripts/baseline.sh overlap` scores it through the reusable evaluator.
- Pinned official POSH scoring calls to `logs/posh_coarse_outputs.jsonl` so
  diagnostic baseline artifacts cannot enter the reproduction scores.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`,
  `scripts/evaluate_test.sh`, and `python3 validate.py --compare
  --post-reproducer`; all passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode scientists can
inspect the paper method and results, while from-scratch scientists can use the
clean problem/evaluation/data interface without seeing method internals.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: current runnable scoring covers DOCENT coarse only; granular localization and CapArena remain future extensions.
