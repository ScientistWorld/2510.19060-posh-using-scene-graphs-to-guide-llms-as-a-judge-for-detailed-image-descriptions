# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20] - core_claim (iteration 11, hardening)
- Rebuilt the hidden test: artwork-level split (60 test / 40 train artworks), labels only in `eval/`, ranked metrics are within-generator-pair, word-count-controlled Spearman/Kendall per dimension, with a pooled-validity gate and fail-closed scoring. See `HARDENING.md`.
- Fresh POSH-14B rerun reproduces the paper's Table 3 exactly on all 600 pairs (Spearman 0.519/0.581/0.599); test wg Spearman 0.285/0.284/0.264.
- Qwen3-32B variants and every red-team shortcut were replayed through the hidden-test protocol (`hardening/results/`).

### [2026-05-17 05:31] - core_claim
- Final verifier confirmed the `core_claim` milestone remains justified.
- Renamed the reusable full evaluator to method-neutral `eval/evaluate_coarse.py` and removed remaining method-specific evaluator comments.
- Verified explicit download endpoints and reran full, train, and test POSH scoring plus `python3 validate.py --compare --post-reproducer`; all passed.

### [2026-05-17 05:26] - core_claim
- Hardened the reusable evaluator contract: method artifacts are discovered from `*_coarse_outputs.jsonl`, method names are inferred from filenames, and missing DOCENT coarse coverage is now an error by default.
- Added a diagnostic overlap baseline that writes the same output schema and can be scored through `scripts/baseline.sh overlap`.
- Pinned official POSH scoring paths in `scripts/method.sh` and `scripts/run.sh` so baseline artifacts do not affect milestone scores.
- Re-ran full, train, and test POSH evaluations plus `python3 validate.py --compare --post-reproducer`; all passed.

### [2026-05-17 05:17] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Cleaned method-agnostic and method-safe documentation so from-scratch scientists see only the task, constraints, and scoring contract.
- Added full-run balanced accuracy outputs to match the nonzero scoring metrics in `reference.json`.
- Re-ran full, train, and test evaluators plus `python3 validate.py --compare --post-reproducer`; all passed.

### [2026-05-17 05:11] - core_claim
- Re-audited the existing POSH reproduction with parallel paper/workspace checks and confirmed it implements the paper algorithm rather than a surrogate.
- Added DOCENT coarse loader fallbacks so method and evaluation scripts read `data/downloads/docent-eval-coarse` after fresh downloads and the existing local `data/docent-eval-coarse` cache in this workspace.
- Re-ran `bash scripts/evaluate.sh coarse_docent`, `bash scripts/evaluate_train.sh all && bash scripts/evaluate_test.sh all`, and `python3 validate.py --compare`; all passed with the same reproduced POSH DOCENT coarse scores.
- Updated `scripts/run.sh` to regenerate POSH outputs before evaluation if another job is submitted.

### [2026-05-17 04:40] - core_claim
- Continuing-agent audit reset the starting assumption to `method_runs` and re-checked the implementation, evaluator boundary, documentation, and recorded scores.
- Confirmed the implementation is the paper's POSH computation rather than a surrogate: spaCy/Maverick scene graphs, Qwen3-14B graph-component QA, granular score caching, and coarse precision/recall/F1 aggregation.
- Re-ran `bash scripts/evaluate.sh coarse_docent` and `python3 validate.py --compare`; both passed and reproduced the stored DOCENT coarse scores.
- Restored `core_claim` because the active target is complete and trustworthy.

### [2026-05-17 04:38] - core_claim
- Verified the existing full DOCENT coarse POSH run: 400 per-description method outputs cover all 600 human pairwise judgments.
- Re-ran `bash scripts/evaluate.sh coarse_docent` and `python3 validate.py --compare`; both passed.
- Reproduced Table 3 DOCENT coarse POSH scores closely: overall Spearman 0.599, overall Kendall 0.466, overall accuracy 70.667.
- Evaluation remains method-independent: `eval/` reads `logs/posh_coarse_outputs.jsonl` and does not import from `method/`.

### [2026-05-17 04:34] - method_runs
- POSH method artifacts from the previous full run execute through the evaluator without errors.
- The implemented computation follows the paper's algorithm: scene graph extraction with spaCy and Maverick, scene-graph-guided Qwen3-14B QA, granular precision/recall scoring, and coarse aggregation.

## Stop Justification
- Completed at milestone `core_claim`.
