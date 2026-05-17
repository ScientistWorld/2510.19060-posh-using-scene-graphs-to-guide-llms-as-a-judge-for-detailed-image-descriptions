# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-17 01:21] - none
- Verified the existing implementation contains the actual POSH algorithm rather than a surrogate.
- Fixed packaging blockers that prevented the previous run from importing POSH and writing valid scores.
- Reworked the DOCENT coarse path so the method writes per-description POSH scores and `eval/` computes the human-correlation metrics independently.
- Prepared a new GPU job to run DOCENT coarse POSH evaluation end-to-end.

### [2026-05-17 01:28] - none
- Fixed a container build failure by removing the deadsnakes PPA from `container.def`.
- Kept Python dependencies in `environment/setup.sh` and added a small `uv` bootstrap fallback.

### [2026-05-17 01:39] - none
- Reviewed failed job `f7d97b1f-586`: POSH reached the method runner, then vLLM import failed on missing `libcudart.so.12`; the evaluator also failed because `python` was unavailable.
- Added CUDA 12.4 toolkit libraries to the container, changed evaluation to `python3`, and moved runtime caches to writable workspace paths.

### [2026-05-17 01:52] - none
- Reviewed failed job `522de810-63a`: CUDA runtime loading progressed, but vLLM import failed from a torch/vLLM ABI mismatch after dependency resolution chose `vllm==0.2.5` with `torch==2.12.0`.
- Pinned torch, vLLM, transformers, and Hugging Face Hub to a coherent modern stack and enabled shell `pipefail` in method execution.

### [2026-05-17 02:07] - none
- Reviewed failed job `c2112731-f56`: vLLM now imports and detects CUDA, so the previous ABI issue is fixed.
- Added explicit `pyarrow` installation after the run failed while loading DOCENT parquet files.

### [2026-05-17 02:18] - none
- Reviewed failed job `e1eebf0c-7fe`: POSH reached scene graph extraction but failed to load `en_core_web_trf` as a spaCy package.
- Switched POSH to load the existing `checkpoints/en_core_web_trf` model directory and updated `download.sh` to recreate that directory from the verified wheel.

### [2026-05-17 02:29] - none
- Reviewed failed job `4ff516ea-4c5`: POSH reached Maverick coreference model loading, then failed on PyTorch 2.6 `weights_only=True` checkpoint loading.
- Patched Maverick loading to use trusted full checkpoint deserialization for the local downloaded model.

### [2026-05-17 02:31] - none
- Reviewed failed job `1a90e220-a4e`: the trusted checkpoint patch ran but did not override Lightning's `weights_only=None` argument.
- Changed the patch to force `weights_only=False` unconditionally for the local Maverick checkpoint load.

### [2026-05-17 02:35] - none
- Reviewed failed job `a9544960-242`: POSH now gets past the Maverick checkpoint fix but fails at spaCy GPU enforcement because the container lacks spaCy's CuPy GPU backend.
- Changed scene graph extraction to prefer spaCy GPU when usable and otherwise run the same parser on CPU, while leaving Qwen/vLLM scoring on GPU.

### [2026-05-17 02:40] - none
- Reviewed failed job `6501164e-076`: spaCy fallback works and POSH reaches Maverick, but Maverick's default CUDA device causes checkpoint restore to fail when PyTorch cannot initialize CUDA.
- Forced Maverick coreference to CPU and added job-start GPU diagnostics before retrying the same POSH DOCENT coarse run.

### [2026-05-17 03:52] - none
- Reviewed killed job `240df84f-63e`: GPUs are visible, but the full DOCENT coarse run exceeded the 1-hour scheduler window before writing method outputs.
- Downloaded Maverick's DeBERTa encoder dependency, redirected Maverick's Hugging Face loads to local offline files, and bounded the next run to a deterministic DOCENT coarse subset.

### [2026-05-17 03:53] - none
- Reviewed failed job `d8d1d87a-aa1`: the bounded offline run completed scene graph extraction but failed when writing the scene graph cache.
- Fixed nested cache directory creation for both scene graphs and QA scorer caches before retrying.

### [2026-05-17 04:20] - none
- Confirmed the workspace already implements POSH's actual computational pipeline: spaCy dependency scene graphs, Maverick coreference merging, Qwen3-14B scene-graph QA scoring, and coarse precision/recall/F1 aggregation.
- Verified `eval/` remains method-agnostic and `python3 validate.py --compare` passes.
- Preparing a bounded DOCENT coarse GPU run after fixing nested cache-directory creation. Current milestone remains `none` until the method completes end-to-end and writes measured scores.

### [2026-05-17 04:39] - none
- Re-audited the continuing workspace: `method/` implements POSH rather than a surrogate, `eval/` reads method outputs without importing `method/`, and current `scores.json` honestly marks the run as uncompleted.
- Fixed two cache robustness issues before retrying: reference scene graphs are now cached under references instead of generations, and QA granular-score cache writes create their target directory at write time.
- Resubmitting the bounded DOCENT coarse run. Current milestone remains `none` until the compute job produces real POSH outputs and scores.

### [2026-05-17 05:02] - method_runs
- Job `b7b57eca-961` completed with exit code 0 and ran the actual POSH pipeline end-to-end on a bounded DOCENT coarse subset.
- The run wrote 7 per-description POSH scores and evaluated 9 covered pairwise rows. This is enough for `method_runs`, but the tiny subset does not support the core claim because omissions and overall correlations are weak.
- Fixed the evaluator output contract by removing diagnostic counts from `scoring/scores.json`, then prepared a larger 64-row DOCENT coarse run to seek a stable core-claim result.

### [2026-05-17 05:26] - method_runs
- Job `d2ce5e5a-58e` completed with exit code 0 on the 64-row DOCENT coarse subset and wrote 44 per-description POSH scores.
- Reproduced positive correlations across all DOCENT coarse dimensions: mistakes Spearman 0.515, omissions Spearman 0.369, and overall Spearman 0.379. This validates the method path but remains below the paper's overall/omission claim on this prefix subset.
- Updated the run scripts to support `POSH_MAX_ROWS=all` and submitted a full DOCENT coarse run, reusing caches from the successful subset jobs.

### [2026-05-17 05:45] - core_claim
- Job `b84e2844-60c` completed with exit code 0 on the full DOCENT coarse split and wrote 400 per-description POSH scores.
- `scripts/evaluate.sh coarse_docent` evaluated all 600 DOCENT coarse pairwise judgments and reproduced the paper's central POSH claim: overall accuracy 70.667, Spearman 0.599, Kendall 0.466.
- `python3 validate.py --compare` passes, with reproduced POSH scores matching the paper's reported Table 3 values within normal rounding noise across mistakes, omissions, and overall quality.

## Stop Justification
- Reached `core_claim` on the paper's central DOCENT coarse benchmark with the actual POSH algorithm and packaged reusable method/evaluation scripts. Remaining paper settings, DOCENT granular localization and CapArena robustness, are documented but not run in this reproduction.
