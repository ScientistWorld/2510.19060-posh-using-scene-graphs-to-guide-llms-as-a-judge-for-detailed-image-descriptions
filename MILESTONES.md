# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-17 04:35] - core_claim
- Audited the continued workspace and confirmed `method/` implements POSH's scene-graph-guided QA scoring rather than a surrogate.
- Reran `scripts/evaluate.sh coarse_docent`; it regenerated measured DOCENT coarse POSH scores matching the prior core claim.
- Reran `scripts/baseline.sh bleu` and `python3 validate.py --compare`; wrapper scripts and structural checks pass.

### [2026-05-17 04:31] - core_claim
- Ran the paper's POSH algorithm end-to-end on the full local DOCENT coarse split.
- Reproduced the core Table 3 DOCENT coarse claim with measured scores: overall Spearman 0.599, overall accuracy 70.667, and comparable mistake/omission correlations.
- `python3 validate.py --compare` passes, including import-separation and method-output evaluation checks.

## Stop Justification
- Completed at milestone `core_claim`.
