# Progress

## What Works
- POSH method implementation (method/posh/): scene graph extraction with spaCy + Maverick coreference, QA scoring with Qwen3-14B via vLLM, coarse/granular aggregation
- Full evaluation pipeline (eval/evaluate_posh.py): granular F1 and coarse correlation metrics
- Baseline evaluation (eval/evaluate_baseline.py): BLEU, ROUGE-L
- DOCENT data loaded: 300 granular + 600 coarse pairwise judgments as parquet files
- Container definition fixed (container.def: apt-get only; setup.sh: pip + model download)
- Qwen3-14B and Maverick models verified at /home/user/checkpoints/
- Container build ready for submission

## Results
GPU job submitted. Awaiting results from compute cluster.

Paper targets:
- Granular: POSH 0.580 mistakes F1, 0.680 omissions F1
- Coarse DOCENT: POSH 60.7% acc, 0.519 Spearman (mistakes), 0.581 Spearman (omissions), 0.599 Spearman (overall)

## Remaining
1. Wait for GPU job results
2. Verify scores against reference.json
3. Run validate.py --compare

## Issues
- Root filesystem is only 64MB — all packages need to be installed via setup.sh on compute node
- Container build is handled by scheduler — needs proper container.def and setup.sh

## Deviations from Paper
None — using paper's exact method, models, and datasets. No scale reductions applied.
