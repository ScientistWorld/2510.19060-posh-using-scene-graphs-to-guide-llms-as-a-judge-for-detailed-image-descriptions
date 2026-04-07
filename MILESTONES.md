# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-06] - none
- Read paper 2510.19060: POSH metric using scene graphs to guide LLMs-as-a-Judge
- Core claim: POSH outperforms all replicable metrics and GPT4o-as-Judge on DOCENT
- Target: Spearman ρ=0.581 omissions, 0.599 overall quality

### [2026-04-06] - none (implementation)
- Implemented POSH in method/posh/: scene graph extraction, QA scorer, coarse aggregation
- Created eval/evaluate_posh.py for granular and coarse evaluation
- Downloaded Qwen3-14B (28GB) and Maverick coreference to /home/user/checkpoints/
- Downloaded DOCENT granular (300) and coarse (600) judgments as local parquet files
- All packages installed to /dev/shm/pylib (64MB rootfs workaround)

### [2026-04-07] - none (validation)
- Fixed Python import structure, validated reference.json (3 experiments, 12 methods)
- Wrote scoring docs: EXPERIMENTS, DIRECTION, CONSTRAINTS, TARGETS
- Fixed run.sh PYTHONPATH for GPU compute nodes

### [2026-04-07] - method_runs
- GPU job submitted for granular_docent evaluation (300 examples, Qwen3-14B)
- Awaiting results to confirm POSH pipeline executes end-to-end
