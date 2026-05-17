# Verification Report

## Initial Assessment

The workspace started at `core_claim`. That milestone is justified: the method
artifacts implement the paper's described computation, the scored DOCENT coarse
results closely match the paper's Table 3 POSH numbers, and evaluation reads
JSONL artifacts rather than importing or rerunning method code.

## Issues Found

- Minor: the reusable top-level evaluator had already been generalized, but its
  filename and comments still named the reproduced method. This was a
  method-agnostic cleanup issue, not a scoring bug.
- Cosmetic: `scripts/baseline.sh` still documented its legacy `bleu` alias as
  the default even though the implemented diagnostic baseline is unigram
  overlap.

## Fixes Applied

- Renamed `eval/evaluate_posh.py` to `eval/evaluate_coarse.py`, changed the
  remaining method-specific comments/function names to neutral artifact
  wording, and rewired `scripts/evaluate.sh`.
- Updated `scripts/baseline.sh` and `scripts/reproduce.sh` to use `overlap` as
  the documented baseline name.
- Added `curl --fail` to the spaCy wheel fetch in `scripts/download.sh`.
- Removed generated Python `__pycache__` directories.
- Verified all explicit download endpoints in `scripts/download.sh`: the
  spaCy model wheel and the Hugging Face API endpoints for Qwen3-14B,
  Maverick, DeBERTa v3 large, DOCENT coarse, DOCENT granular, and DOCENT all
  returned HTTP 200.
- Re-ran:
  `COARSE_OUTPUTS_GLOB=/home/user/logs/posh_coarse_outputs.jsonl bash scripts/evaluate.sh coarse_docent`,
  `COARSE_OUTPUTS_GLOB=/home/user/logs/posh_coarse_outputs.jsonl bash scripts/evaluate_train.sh all`,
  `COARSE_OUTPUTS_GLOB=/home/user/logs/posh_coarse_outputs.jsonl bash scripts/evaluate_test.sh all`,
  and `python3 validate.py --compare --post-reproducer`; all passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode scientists can
inspect the paper method and results, while from-scratch scientists get a
method-agnostic problem definition, fixed data interface, and reusable
evaluator. The scoring rubric rewards agreement with human pairwise judgments
and includes balanced accuracy checks to discourage tie-heavy shortcuts.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: current runnable scoring covers DOCENT coarse only; granular localization and CapArena remain future extensions.
