# Progress

## What Works
- The paper's POSH algorithm is implemented under `method/posh/`: text scene graph extraction with spaCy + Maverick coreference, scene-graph component QA with Qwen3-14B through vLLM, granular precision/recall scores, and coarse precision/recall/F1 aggregation.
- DOCENT coarse and granular parquet files are present locally under `data/`.
- Qwen3-14B, Maverick, and `en_core_web_trf` checkpoints are present under `checkpoints/`.
- `scripts/method.sh` now runs the proposed method for DOCENT coarse and writes per-description POSH scores to `logs/posh_coarse_outputs.jsonl`.
- `scripts/evaluate.sh` is method-agnostic: it reads those method outputs, computes DOCENT coarse accuracy/correlations against human judgments, and writes `scoring/scores.json`.
- `python validate.py --compare` passes with measured POSH subset scores.

## Results
- Job `b7b57eca-961` completed successfully and ran POSH end-to-end on a deterministic DOCENT coarse subset, reaching `method_runs`.
- Current reproduced POSH subset scores on 9 covered pairwise rows: mistakes acc 66.7 / Spearman 0.840 / Kendall 0.712; omissions acc 55.6 / Spearman 0.009 / Kendall 0.000; overall acc 55.6 / Spearman -0.078 / Kendall -0.093.
- Job `d2ce5e5a-58e` completed successfully on a 64-row DOCENT coarse subset and wrote 44 per-description POSH scores.
- Current reproduced POSH 64-row subset scores: mistakes acc 66.7 / Spearman 0.515 / Kendall 0.405; omissions acc 53.0 / Spearman 0.369 / Kendall 0.266; overall acc 59.1 / Spearman 0.379 / Kendall 0.283.
- These scores are measured, not copied from the paper. They validate the method path but remain too weak on omissions and overall quality to support `core_claim`.
- The previous attempted run failed before POSH executed because `posh` was not on the import path.
- The latest attempted run reached the POSH entrypoint but failed while importing vLLM because the container lacked CUDA runtime libraries (`libcudart.so.12`); evaluation also failed because `scripts/evaluate.sh` invoked `python` instead of `python3`.
- Job `522de810-63a` confirmed CUDA libraries are now present, but vLLM still failed at import with an ABI mismatch against PyTorch (`undefined symbol: c10::cuda::SetDevice`) because the resolver installed `vllm==0.2.5` with `torch==2.12.0`.
- Job `c2112731-f56` confirmed the pinned torch/vLLM stack imports and detects CUDA. POSH then failed at DOCENT parquet loading because the new dependency set did not include a parquet engine.
- Job `e1eebf0c-7fe` confirmed DOCENT parquet loading proceeds into POSH scene graph extraction, then failed because `spacy.load("en_core_web_trf")` could not find an installed package in the compute overlay.
- Job `4ff516ea-4c5` confirmed spaCy parsing starts and Maverick loading is reached. It failed because PyTorch 2.6 defaults `torch.load` to `weights_only=True`, while the trusted Maverick Lightning checkpoint contains OmegaConf configuration objects.
- Job `1a90e220-a4e` confirmed the trusted checkpoint-loading patch was invoked, but Lightning passed `weights_only=None`, so the first patch did not override the argument.
- Job `a9544960-242` confirmed the Maverick checkpoint issue was cleared far enough to re-enter POSH initialization, but spaCy failed on `require_gpu()` because the compute image does not include spaCy's CuPy-backed GPU stack even though vLLM can see CUDA.
- Job `6501164e-076` confirmed spaCy CPU fallback works and POSH reaches Maverick coreference loading. Maverick then failed because its default `device="cuda"` forced PyTorch CUDA initialization during checkpoint restore.
- Job `240df84f-63e` confirmed GPUs are visible on the compute node and spaCy/Maverick startup begins, but the full DOCENT run was orphan-killed at the 1-hour scheduler limit before any outputs were written. The run also exposed that Maverick depends on the DeBERTa v3 large encoder at runtime.
- Job `d8d1d87a-aa1` confirmed the bounded offline setup works through scene graph extraction on the DOCENT subset. It failed when writing the scene-graph cache because the nested cache directory had not been created.
- `scoring/scores.json` now contains measured POSH scores only for the completed bounded subset. The evaluator contract was fixed so diagnostic coverage counts are not written as scored metrics.

## Remaining
1. Run the full DOCENT coarse split and verify whether POSH's omissions and overall-quality correlations approach the paper's reported behavior.
2. If the full run is still below the core claim, inspect the covered examples and metric implementation while preserving the POSH algorithm and DOCENT protocol.
3. If the full run supports the core claim, update `MILESTONES.md`, `PROGRESS.md`, and final scoring documentation.

## Issues
- The current runnable target covers DOCENT coarse. DOCENT granular and CapArena remain paper-reported in `reference.json` but are not packaged as current scoring targets.
- `environment/setup.sh` has been corrected to install Python packages with `uv pip install --system`; the next job will verify the container setup.
- The first retry container build failed because `container.def` used the deadsnakes PPA, and `add-apt-repository` failed under fakeroot when starting `gpg-agent`. The container now uses Ubuntu 22.04's default Python 3.10 packages and avoids that PPA.
- The next retry adds CUDA 12.4 system libraries to the container, switches evaluation to `python3`, and uses workspace-local Hugging Face caches so the job can write tokenizer/model cache metadata.
- The next overlay install pins a coherent `torch==2.6.0`, `vllm==0.8.5.post1`, `transformers==4.51.3`, and `huggingface-hub==0.36.2` stack. `scripts/method.sh` now uses `pipefail` so evaluator failures cannot mask method-run failures.
- `pyarrow==24.0.0` is now explicitly installed so DOCENT parquet files load under both `method/` and `eval/`.
- POSH now loads the spaCy transformer model by filesystem path (`checkpoints/en_core_web_trf`) instead of by package name. `scripts/download.sh` extracts that checkpoint from the verified wheel so fresh clones can recreate it.
- Maverick checkpoint loading is patched locally to force `torch.load(..., weights_only=False)` for the trusted downloaded checkpoint, matching the behavior expected by the Maverick release before PyTorch 2.6 changed the default.
- Scene graph parsing now uses `spacy.prefer_gpu()` instead of `spacy.require_gpu()`, preserving GPU use when available while allowing the parser to run on CPU when spaCy lacks GPU support. The Qwen/vLLM QA step still runs on the requested GPU.
- Scene-graph cache filenames are sanitized so filesystem model paths remain inside `checkpoints/cache`.
- Maverick coreference loading now passes `device="cpu"` explicitly. This keeps the paper's coreference-based scene graph algorithm intact while avoiding a CUDA dependency for the auxiliary coreference pass.
- `scripts/run.sh` prints a short GPU diagnostic before running POSH so the next job log records whether PyTorch and `nvidia-smi` can see the allocated device.
- `checkpoints/deberta-v3-large` has been downloaded and `scripts/download.sh` now recreates it. Maverick's internal Hugging Face calls are redirected to this local path and jobs run in offline mode to avoid hidden compute-node network hangs.
- The next DOCENT coarse job uses `POSH_MAX_ROWS=all`, i.e. the full local DOCENT coarse split. `scripts/method.sh` still accepts numeric `POSH_MAX_ROWS` values for bounded retries.
- Scene graph and granular QA cache writers now create nested cache directories before writing.
- Continuing-agent audit on 2026-05-17 found the implementation is a real POSH reproduction and the evaluation boundary is method-independent. It also fixed reference scene-graph caching and made QA cache writes robust against missing directories before resubmission.

## Deviations from Paper
- No algorithmic deviation is intended for POSH on DOCENT.
- The current completed scores are from a deterministic 64-row DOCENT coarse subset. The next submitted run targets the full DOCENT coarse benchmark now that cache and runtime issues are resolved.
- DOCENT granular localization and CapArena robustness are omitted from the current runnable reproduction to focus the first successful job on the paper's core DOCENT coarse claim.
