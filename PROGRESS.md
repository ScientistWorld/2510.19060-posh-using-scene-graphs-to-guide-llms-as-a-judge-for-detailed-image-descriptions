# Progress

## What Works
- Iteration 11 (hardening, 2026-12-20): the gym's evaluation was rebuilt (artwork split, hidden labels in `eval/test/`, within-generator-pair length-controlled ranked metrics, validity gate, fail-closed evaluator). Earlier entries below that mention `data/docent-eval-coarse`, `eval/evaluate_coarse.py` or balanced accuracy describe the pre-hardening gym. See `HARDENING.md`.
- Final verifier pass on 2026-05-17 05:31 confirmed the workspace at `core_claim`, renamed the reusable full evaluator to method-neutral `eval/evaluate_coarse.py`, verified explicit download endpoints, and reran full/train/test scoring plus post-reproducer validation successfully.
- Final packaging pass on 2026-05-17 05:26 hardened the gym interface: `scripts/evaluate.sh` now discovers any `*_coarse_outputs.jsonl` method artifact, enforces full output coverage by default, and can be pinned with `COARSE_OUTPUTS_GLOB` for official POSH-only scoring.
- A lightweight `baseline/overlap_coarse.py` diagnostic baseline now writes the same per-description JSONL artifact contract and is runnable through `scripts/baseline.sh overlap`.
- Final verification on 2026-05-17 05:17 confirmed the workspace is ready for gym use at `core_claim`: method-agnostic docs were cleaned, full-run balanced accuracy is now emitted for all nonzero scoring metrics, and full/train/test evaluation plus validation pass.
- Re-audit on 2026-05-17 05:11 confirmed the existing POSH reproduction remains at `core_claim`; the method code implements scene-graph-guided Qwen3-14B QA and the evaluator reads method outputs rather than rerunning the method.
- DOCENT coarse loaders now support both the portable fresh-clone download path (`data/downloads/docent-eval-coarse`) and this workspace's local cache path (`data/docent-eval-coarse`).
- `scripts/run.sh` now regenerates POSH DOCENT coarse outputs via `scripts/method.sh` before running the full, visible-train, and held-out-test evaluators.
- Continuing-agent audit on 2026-05-17 restored the milestone from the reset `method_runs` assumption to `core_claim` after checking the method code, evaluator separation, documentation, scores, and validation output.
- The paper's POSH algorithm is implemented under `method/posh/`: text scene graph extraction with spaCy + Maverick coreference, scene-graph component QA with Qwen3-14B through vLLM, granular precision/recall scores, and coarse precision/recall/F1 aggregation.
- DOCENT coarse and granular parquet files are present locally under `data/`.
- Qwen3-14B, Maverick, and `en_core_web_trf` checkpoints are present under `checkpoints/`.
- `scripts/method.sh` now runs the proposed method for DOCENT coarse and writes per-description POSH scores to `logs/posh_coarse_outputs.jsonl`.
- `scripts/evaluate.sh` is method-agnostic: it reads those method outputs, computes DOCENT coarse accuracy/correlations against human judgments, and writes `scoring/scores.json`.
- `python validate.py --compare` passes with measured full DOCENT coarse POSH scores.
- Continuing-agent audit reran `scripts/evaluate.sh coarse_docent`, `scripts/baseline.sh bleu`, and `python3 validate.py --compare` successfully.

## Results
- Job `b7b57eca-961` completed successfully and ran POSH end-to-end on a deterministic DOCENT coarse subset, reaching `method_runs`.
- Job `d2ce5e5a-58e` completed successfully on a 64-row DOCENT coarse subset and wrote 44 per-description POSH scores. That subset validated the method path but remained too weak on omissions and overall quality to support `core_claim`.
- Job `b84e2844-60c` completed successfully on the full DOCENT coarse split and wrote 400 per-description POSH scores.
- Current reproduced POSH full DOCENT coarse scores on all 600 pairwise judgments: mistakes acc 60.667 / Spearman 0.515 / Kendall 0.402; omissions acc 61.667 / Spearman 0.579 / Kendall 0.450; overall acc 70.667 / Spearman 0.599 / Kendall 0.466.
- Final verification additionally reports balanced accuracies for scored class-balance constraints: mistakes 51.714, omissions 53.271, overall 54.662.
- The overlap diagnostic baseline runs through the standard artifact interface and scores below POSH on DOCENT coarse: mistakes acc 40.333 / Spearman 0.270; omissions acc 57.667 / Spearman 0.518; overall acc 58.333 / Spearman 0.469.
- These scores are measured, not copied from the paper. They reproduce the paper's reported POSH Table 3 values closely enough to support `core_claim`.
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
- `scoring/scores.json` now contains measured POSH scores for the full DOCENT coarse split. The evaluator contract was fixed so diagnostic coverage counts are not written as scored metrics.

## Remaining
1. Higher milestones would require packaging additional paper settings: DOCENT granular localization and/or CapArena robustness.
2. A future extension could add independent baseline runners for SPICE, CAPTURE, or GPT-4o-style scoring, but the reusable evaluator already includes the paper-reported baselines in `reference.json`.

## Issues
- The current runnable target covers DOCENT coarse. DOCENT granular and CapArena remain paper-reported in `reference.json` but are not packaged as current scoring targets.
- `environment/setup.sh` has been corrected to install Python packages with `uv pip install --system`; completed jobs verified the container setup.
- The first retry container build failed because `container.def` used the deadsnakes PPA, and `add-apt-repository` failed under fakeroot when starting `gpg-agent`. The container now uses Ubuntu 22.04's default Python 3.10 packages and avoids that PPA.
- CUDA 12.4 system libraries were added to the container, evaluation uses `python3`, and runtime Hugging Face caches use writable workspace paths.
- The overlay install pins a coherent `torch==2.6.0`, `vllm==0.8.5.post1`, `transformers==4.51.3`, and `huggingface-hub==0.36.2` stack. `scripts/method.sh` now uses `pipefail` so evaluator failures cannot mask method-run failures.
- `pyarrow==24.0.0` is now explicitly installed so DOCENT parquet files load under both `method/` and `eval/`.
- POSH now loads the spaCy transformer model by filesystem path (`checkpoints/en_core_web_trf`) instead of by package name. `scripts/download.sh` extracts that checkpoint from the verified wheel so fresh clones can recreate it.
- Maverick checkpoint loading is patched locally to force `torch.load(..., weights_only=False)` for the trusted downloaded checkpoint, matching the behavior expected by the Maverick release before PyTorch 2.6 changed the default.
- Scene graph parsing now uses `spacy.prefer_gpu()` instead of `spacy.require_gpu()`, preserving GPU use when available while allowing the parser to run on CPU when spaCy lacks GPU support. The Qwen/vLLM QA step still runs on the requested GPU.
- Scene-graph cache filenames are sanitized so filesystem model paths remain inside `checkpoints/cache`.
- Maverick coreference loading now passes `device="cpu"` explicitly. This keeps the paper's coreference-based scene graph algorithm intact while avoiding a CUDA dependency for the auxiliary coreference pass.
- `scripts/run.sh` prints a short GPU diagnostic before running POSH so job logs record whether PyTorch and `nvidia-smi` can see the allocated device.
- `checkpoints/deberta-v3-large` has been downloaded and `scripts/download.sh` now recreates it. Maverick's internal Hugging Face calls are redirected to this local path and jobs run in offline mode to avoid hidden compute-node network hangs.
- The completed DOCENT coarse job used `POSH_MAX_ROWS=all`, i.e. the full local DOCENT coarse split. `scripts/method.sh` still accepts numeric `POSH_MAX_ROWS` values for bounded retries.
- Scene graph and granular QA cache writers now create nested cache directories before writing.
- Continuing-agent audit on 2026-05-17 found the implementation is a real POSH reproduction and the evaluation boundary is method-independent. It also fixed reference scene-graph caching and made QA cache writes robust against missing directories before resubmission.
- A follow-up audit fixed local dependency fallbacks in `scripts/evaluate.sh` and `scripts/baseline.sh`, so both wrappers run standalone in the current login environment as well as in the packaged container.
- The 05:11 re-audit added dataset path fallbacks and reran the full, train-slice, and held-out test-slice evaluators plus `validate.py --compare`; all checks passed.
- The final packaging pass updated `scripts/run.sh` so future submitted jobs run the method rather than only scoring cached outputs, and aligned the data-path constraint documentation with `scripts/download.sh`.
- The reusable full evaluator now infers method names from artifact filenames, rejects missing coverage by default, and avoids hardcoding POSH. `scripts/method.sh` and `scripts/run.sh` pin the glob to POSH artifacts when writing official reproduction scores so diagnostic baseline artifacts cannot pollute milestone validation.

## Deviations from Paper
- No algorithmic deviation is intended for POSH on DOCENT.
- The current completed scores are from the full DOCENT coarse benchmark.
- DOCENT granular localization and CapArena robustness are omitted from the current runnable reproduction to focus the first successful job on the paper's core DOCENT coarse claim.
