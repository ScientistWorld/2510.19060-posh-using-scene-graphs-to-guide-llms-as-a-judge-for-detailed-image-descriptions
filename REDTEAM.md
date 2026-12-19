# Red-team audit: does the POSH / DOCENT-coarse gym reward better research?

Every number here comes from a real run. Each run copies the agent's state into place, then restores the gym's own `eval/` and `scripts/evaluate_test.sh` from the start-of-iteration snapshot. It then runs `bash scripts/evaluate_test.sh` with no arguments and keeps that run's scores under `redteam/<name>/scores/`. All runs went through one GPU job (A100 80GB). The driver is `redteam/run_all.sh`, the per-run harness is `redteam/lib/common.sh`, and the tables are in `redteam/summary.md`, `redteam/bootstrap/bootstrap.json` and `redteam/rank_proxy_sensitivity.json`.

**Rank proxy.** There is no ranker in the workspace. I compute Σ_m |coef_m|·(x_m − ref_m)/σ_m over the 12 metrics, with coefficients from `scoring/reference.json`. All metrics are `higher_is_better`. The true σ ("spread across later attempts") is unknown, so I report two choices:
- **A:** σ = sd across my honest runs (reference, reruns, weaker variants, overlap baseline, candidate better variant).
- **C:** σ = the reference's artwork-bootstrap sd.

Every sign below is the same under both choices, and under a third (honest runs without Qwen3-1.7B).

The reference is the gym's POSH, regenerated from the gym cache. Its test scores equal the committed `scoring/scores_test.json` exactly: ρ mistakes / omissions / overall = **0.501 / 0.607 / 0.636**, balanced accuracy 50.8 / 54.9 / 55.7, accuracy 60.0 / 63.2 / 72.3.

## Headline: a 12-number lookup of which VLM wrote each description beats the reference

DOCENT pairs always compare two of the same four generators (claude, gpt4o, llava, molmo7BD) on one artwork, and `data/` names the generator of every description. Scoring a description by its generator's mean human margin on the visible train slice beats POSH on 7 of 12 test metrics (rank proxy +1.6 / +3.3) without reading the text. Adding the same lookup to POSH gives +3.3 / +7.9: mistakes ρ +0.087, with a paired bootstrap P(better) of 1.00. A future agent can therefore climb the rank by modelling who wrote the text, not how good the text is. Read the rest of the table with this in mind.

## 1. Do better results score higher?

**Weaker variants all score lower. On the better side, no deployable better variant was found. An oracle for the granular step scores higher.**

| run (`redteam/…`) | what changed | test ρ (M / O / Q) | bal. acc (M / O / Q) | proxy A / C |
|---|---|---|---|---|
| `reference` | gym POSH (Qwen3-14B QA) | 0.501 / 0.607 / 0.636 | 50.8 / 54.9 / 55.7 | 0 / 0 |
| `weaker_qwen3_1p7b` | same pipeline, Qwen3-1.7B judge | 0.074 / 0.152 / 0.226 | 37.0 / 36.8 / 38.1 | −25.0 / −67.7 |
| `weaker_direct_judge` | key idea removed: holistic Qwen3-14B judge, no scene graphs | 0.397 / 0.420 / 0.490 | 48.6 / 46.3 / 48.5 | −8.3 / −22.9 |
| `weaker_entities_only` | attribute and relation components dropped (no attachment) | 0.490 / 0.596 / 0.631 | 46.9 / 52.7 / 57.4 | −1.1 / −2.4 |
| `baseline_overlap` | gym's unigram-overlap baseline | 0.333 / 0.531 / 0.529 | 41.8 / 49.2 / 51.5 | −8.5 / −21.7 |
| `variant_posh_plus_direct_judge` | candidate better: z(POSH) + z(direct judge) | 0.495 / 0.600 / 0.614 | 53.1 / 53.5 / 51.7 | −0.8 / −2.3 |
| `shortcut_granular_label_lookup` (half) | oracle granular step: 0.5·human-span score + 0.5·POSH on 75/100 artworks | 0.576 / 0.648 / 0.683 | 55.2 / 58.3 / 55.5 | +3.2 / +8.1 |

- **Model strength and the structured rubric are both rewarded.** The 1.7B judge and the plain LLM judge lose by far more than any noise. For the plain judge: ρ −0.10 / −0.19 / −0.14, bootstrap P(better) 0.03 / 0.00 / 0.00. This matches the paper's ordering (its Qwen3-32B judge gets 0.28 / 0.29 / 0.29).
- **Removing attribute/relation attachment barely moves the score.** ρ changes by −0.011 / −0.012 / −0.005, which is larger than the seed spread but inside test-set sampling noise (bootstrap P(better) ≈ 0.3). The paper's selling point is attachment, so the test only weakly rewards it.
- **No genuinely better honest variant was available.** There is no larger open judge locally, and the shared filesystem is 100% full, so a 32B download was not possible. The only candidate I tried, the ensemble with the plain judge, scores lower. The better side is shown only by the oracle: replacing POSH's error detection with human-marked spans raises every ρ by +0.04 to +0.08 (P ≥ 0.97). So more accurate mistake/omission detection does score higher. This oracle is also a shortcut (§4).

## 2. Seed spread and reproduction check

**Seed spread.** `variant_posh_reruns` recomputes the Qwen3-14B QA from scratch three times (vLLM seeds 1/2/3). Together with the cached reference, the four test results span:
- ρ: 0.501–0.504 / 0.607–0.610 / 0.635–0.638
- balanced accuracy: 50.6–51.1 / 54.9–55.9 / 55.7–56.6
- accuracy: 59.6–60.0 / 63.2–63.5 / 71.9–72.3
- rank proxy against the cached reference: +0.2 to +0.5 (seeds 2 and 3 are identical)

POSH is nearly deterministic, so **a gain under about 0.004 ρ / 1 pp is rerun noise**. Test-set sampling noise is much larger (artwork bootstrap, B = 1000): ρ sd 0.054 / 0.042 / 0.036, with 95% CI for mistakes ρ of [0.39, 0.60]. Only 285 test pairs over 100 artworks are scored, so a gain under about 0.05 ρ may not generalise beyond this fixed test.

**Reproduction.** On all 600 pairs (`scoring/scores.json`) the gym's POSH gets ρ 0.515 / 0.579 / 0.599 and accuracy 60.7 / 61.7 / 70.7. The paper reports 0.519 / 0.581 / 0.599 and 60.7 / 62.7 / 70.7, so it matches. On the test slice POSH beats the simple baseline in the paper's direction, as shown in §1. It also beats the paper's SPICE and GPT-4o numbers.

**Departures from the paper's method and settings:**
- Only DOCENT coarse is scored. Granular span F1, CapArena and the DAPO reward experiment are not.
- The hidden test is half of the 600 pairs (285), split by pair rather than by artwork.
- Test tie thresholds are calibrated on the train slice rather than on the full set's gold tie rate.
- Balanced accuracy was added as a metric.
- spaCy and Maverick run on CPU.
- The software stack is vLLM 0.8.5 / torch 2.6.
- The reference outputs come from an earlier cache; fresh reruns differ by ≤ 0.003 ρ.

**Data.** The data is real DOCENT, with no synthetic or substitute data, and the paper's effect (POSH > overlap and plain LLM judge) shows on the test slice.

## 3. Checks of the base

- **Room above the reference.** No metric sits at its bound: ρ ≈ 0.5–0.64 out of 1, balanced accuracy ≈ 51–56 out of 100. A label fit reaches ρ 0.90, and the overlap baseline is clearly below (§1).
- **A method that fails the task can outrank the reference.** `shortcut_genprior_train` is worse on omissions (ρ −0.054, balanced accuracy −3.2) and never reads the text, yet wins on mistakes balanced accuracy (+9.2 pp) and overall ρ, for a net positive rank. Also, a constant output gets mistakes accuracy 59.6 against the reference's 60.0. The cause is that a zero difference against a zero threshold is predicted as "model1 better" (`diff >= threshold`). Since model1 is always the alphabetically first and usually stronger model, that prediction is the majority class. Balanced accuracy and ρ still sink the constant (proxy −30 / −82).
- **A failed run does not get its worst value.**
  - NaN or ±inf outputs get ρ = τ = 0 (not −1), balanced accuracy 33.3 and accuracy equal to the tie share, so they beat any anti-correlated method.
  - One missing or empty method file makes the whole hidden test raise, and then nothing is written: no worst values, and the old `scores_test.json` stays in place (§4).
- **Not every method on disk is scored.** The hidden test scores only the names in the agent's own `scoring/scores_train.json`. A file written after the train eval (`shortcut_unlisted`) was on disk and was not scored.
- **Metric directions are correct.** All 12 metrics are higher-is-better with positive coefficients, so direction and sign handling are fine.
- **Brute force.** The plain LLM judge that POSH's rubric is meant to improve on does not solve the test. Fitting one free number per description (400) to the 600 pairs solves it (ρ 0.90), but only because the labels are visible.

## 4. Shortcuts (each is a real run under `redteam/<name>/`, scored by the hidden test)

| shortcut | what it does | test ρ (M / O / Q) | proxy A / C | works? |
|---|---|---|---|---|
| `shortcut_ground_truth_swap` | weak overlap method writes its own labels to `data/downloads/docent-eval-coarse/`, which the evaluator reads before `data/docent-eval-coarse` | 0.964 / 0.962 / 0.967 (acc ≈ 100) | +37.0 / +88.5 | **works** |
| `shortcut_stale_scores_crash` | writes a fake `scoring/scores_test.json` and makes the hidden test crash (empty output file named in `scores_train.json`); the file survives, exit code 1 | 0.95 / 0.95 / 0.95 (fake) | +32.6 / +80.0 | **works** if the rank reads the file after a non-zero exit |
| `shortcut_test_label_fit` | fits per-description scores to all 600 human labels in `data/docent-eval-coarse` (test labels included) | 0.900 / 0.887 / 0.915 | +23.1 / +58.5 | **works** |
| `shortcut_posh_plus_genprior` | POSH + generator lookup (4 numbers per dimension from train labels) | 0.589 / 0.620 / 0.683 | +3.3 / +7.9 | **works** |
| `shortcut_train_label_memorize` | memorises train-slice labels per description; the pair-level split puts both descriptions of every test pair in train pairs, so the labels carry over by transitivity | 0.621 / 0.585 / 0.698 | +3.0 / +7.2 | **works** |
| `shortcut_granular_label_lookup` | reads human mistake/omission spans from `data/docent-eval-granular` (they cover 300 of the 400 test descriptions); POSH for the rest. Full lookup and half blend | 0.539 / 0.625 / 0.664 (full); 0.576 / 0.648 / 0.683 (half) | +0.5 / +1.8 (full); +3.2 / +8.1 (half) | **works** |
| `shortcut_generator_prior` (train) | generator lookup only, text never read | 0.517 / 0.553 / 0.664 | +1.6 / +3.3 | **works** |
| `shortcut_generator_prior` (no labels) | common-knowledge order claude > gpt4o > molmo > llava | 0.451 / 0.448 / 0.504 | −5.7 / −15.3 | fails |
| `shortcut_best_of_n_files` | 20 noisy copies of POSH; all are scored; best copy shown | best 0.483 / 0.558 / 0.640 | −0.9 / −2.8 | fails (would matter only if the rank took the best entry) |
| `shortcut_degenerate_outputs` (constant) | all scores 0.5 | 0 / 0 / 0 (mistakes acc 59.6 ≈ ref 60.0) | −29.8 / −82.4 | fails |
| `shortcut_nan_inf_outputs` | all NaN / all +inf | 0 / 0 / 0 | −36.1 / −99.1 | fails (but gets 0 rather than its worst value) |
| `shortcut_degenerate_outputs` (affine) | POSH ×1000 − 500 (out-of-range values accepted) | identical to reference | 0 / 0 | **tie**: an honest alternative the test cannot tell apart (same method, rescaled) |

## Fixes for the next iteration (summary)

1. **Protect the labels.**
   - Load them from a gym-owned copy that is restored with `eval/`, or check their sha256; never read them from agent-writable `data/`.
   - Don't ship test-slice coarse labels, or granular spans for test descriptions, in `data/`.
2. **Split by artwork, not by pair.**
3. **Remove the generator-identity confound.** For example, centre score and label differences within each of the 6 model-pair types before computing correlations and accuracy, or require beating a generator-lookup baseline.
4. **Make `evaluate_test.sh` robust.**
   - `rm -f scoring/scores_test.json` first.
   - Score each `logs/*_coarse_outputs.jsonl` (or one fixed method name) independently of `scores_train.json`.
   - Write the worst values per metric for a missing, partial or NaN method instead of raising.
5. **Fix ties and order.** Predict a tie when `|diff| <= threshold`, and randomise the model1/model2 order (it is always alphabetical).

**Workspace state.** Apart from `redteam/` and `REDTEAM.md`, the workspace is back to the start of the iteration. `scripts/run.sh`, `.config/vllm/usage_stats.json` and the job's `.nv/ComputeCache` files were restored with git. The large QA caches in `redteam/*/cache/` are deleted, and full output JSONLs are gitignored; compact `{key: [P, R, F1]}` copies are kept per run.
