# Progress

## What Works
- POSH method implementation (method/posh/): scene graph extraction with spaCy + Maverick coreference, QA scoring with Qwen3-14B via vLLM, coarse/granular aggregation
- Full evaluation pipeline (eval/evaluate_posh.py): granular F1 and coarse correlation metrics
- Baseline evaluation (eval/evaluate_baseline.py): BLEU, ROUGE-L
- All Python packages installed to /dev/shm/pylib (root filesystem is 64MB)
- Models downloaded: Qwen3-14B (28GB), Maverick coreference
- DOCENT data loaded: 300 granular + 600 coarse pairwise judgments as parquet files
- GPU job submitted for granular_docent evaluation

## Results
Not yet available — waiting for GPU job results.

Paper targets:
- Granular: POSH 0.580 mistakes F1, 0.680 omissions F1
- Coarse DOCENT: POSH 60.7% acc, 0.519 Spearman (mistakes), 0.581 Spearman (omissions), 0.599 Spearman (overall)
- Coarse CapArena: POSH 0.931 Spearman, 0.796 Kendall

## Remaining
1. Wait for granular_docent GPU job results
2. Run coarse_docent evaluation
3. Optionally run coarse_caparena (requires downloading CapArena images)
4. Generate scoring/scores.json
5. Compare reproduced numbers against reference.json
6. Run validate.py --compare

## Issues
- Root filesystem is only 64MB — all packages installed to /dev/shm/pylib tmpfs
- Background install tasks that tried /usr/local failed (no space) — manual install to /dev/shm/pylib succeeded
- spacy.require_gpu() called unconditionally in POSH — will only work on GPU nodes

## Deviations from Paper
None yet — using paper's exact method, models, and datasets. No scale reductions applied.

