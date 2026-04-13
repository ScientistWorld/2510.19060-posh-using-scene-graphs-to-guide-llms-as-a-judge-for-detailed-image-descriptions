# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10] - none
- Read and analyzed the POSH paper (arXiv:2510.19060)
- POSH: scene graph-guided LLM-as-Judge for detailed image description evaluation
- Core method: extract scene graphs via spaCy + Maverick coref, QA scoring with Qwen3-14B
- Fixed container.def (removed pip install from container.def, kept only apt-get packages)
- Updated reference.json with paper's Table 2 and Table 3 numbers
- Verified DOCENT eval data is accessible (300 coarse, 300 granular examples)
- Confirmed Qwen3-14B and Maverick models are in /home/user/checkpoints/
- POSH implementation in method/posh/ is complete
- Eval pipeline in eval/evaluate_posh.py is complete
- Preparing GPU job to run POSH coarse and granular evaluation on DOCENT

### [2026-04-10] - method_runs
- **Implementation**: POSH method fully implemented in `method/posh/`
  - Scene graph extraction via spaCy `en_core_web_trf` + Maverick coreference
  - QA-based granular scoring via vLLM + Qwen3-14B
  - Coarse score aggregation (precision/recall/F1)
  - Evaluation pipeline for DOCENT coarse and granular benchmarks
- **Environment**: Container definition ready, setup.sh has all dependencies
- **Data**: DOCENT coarse (600 pairs) and granular (300 spans) judgments loaded
- **Models**: Qwen3-14B and Maverick checkpoints verified at `/home/user/checkpoints/`

### [2026-04-13] - method_runs
- Verified all implementation files, data, and models are in place
- Previous GPU job submission had no output (no scores.json, no logs)
- Re-submitting GPU job with corrected milestone tracking
