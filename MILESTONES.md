# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
- Completed at milestone `core_claim`. Higher milestones would require packaging additional paper settings such as DOCENT granular localization or CapArena robustness, but the reusable environment now reproduces the paper's central DOCENT coarse claim with measured scores.
