# Hardening (iteration 11): POSH / DOCENT-coarse gym

Every "after" number in this file comes from job `db1444a9-ab7` (2×A100, one job). That job did four things:

- reran POSH-14B from scratch with nothing else on the GPUs;
- reran the two gym baselines;
- ran two Qwen3-32B variants;
- replayed each variant and shortcut through the hidden-test steps with `hardening/lib.sh`. That harness copies the agent's state into place, restores the gym's `eval/`, `scripts/evaluate_test.sh` and data, then runs `bash scripts/evaluate_test.sh` with no arguments.

The tables are in `hardening/results/summary.md` and `analysis.txt`, and the per-run score files are in `hardening/results/<run>/`. "Before" numbers are the red-team runs in `REDTEAM.md`. They are against the old test (285 pairs, pair-level split, pooled metrics, 12 ranked metrics), so their rank-proxy units differ from the new ones.

**Rank proxy (after).** Σ |coef| · (x − ref) / σ over the 6 ranked metrics. σ is the sd across the honest runs:

| metric | σ |
|---|---|
| M ρ | 0.125 |
| M τ | 0.092 |
| O ρ | 0.074 |
| O τ | 0.066 |
| Q ρ | 0.052 |
| Q τ | 0.044 |

The paired test is a 1000-resample artwork bootstrap of (method − reference) on the same 360 pairs; "P" is P(method > reference).

## What was wrong, and what changed

REDTEAM found:

- The labels lived in agent-writable `data/`; this enabled the ground-truth swap, the stale-score crash and the test-label fit.
- A pair-level split let train labels carry over to test pairs.
- Granular spans for test descriptions were shipped.
- NaN/inf outputs scored 0 instead of their worst value.
- Only the methods listed in `scores_train.json` were scored.
- Most importantly, a **4-number lookup of which VLM wrote the text** beat POSH. DOCENT pairs always compare the same four generators, and the old pooled metrics rewarded knowing who wrote a description, not how good it is.

Changes, all applied together:

1. **Artwork-level split, labels only in `eval/`.**
   - 60 test artworks (360 pairs) and 40 train artworks (240 pairs). The split was chosen among 5000 seeded splits to balance the label distribution per generator pair; it uses labels only (`eval/test/build_split.py`).
   - Test labels live only in `eval/test/docent_coarse_test_labels.json`, keyed by sha256 of the texts and checked against a sha256 constant in the evaluator. The train copy is in `eval/train/`.
   - `data/` now holds only:
     - `data/docent_coarse/descriptions.jsonl`: the 400 descriptions, with no labels and no generator names;
     - `train_pairs.jsonl`: train labels and generator names;
     - `data/docent_granular/train_spans.jsonl`: train artworks only.
   - The raw DOCENT judgment parquets and the red-team label-derived `compact_outputs.json` files were removed from the tree. `download.sh` no longer fetches the judgment datasets.
2. **New ranked metrics.** Per dimension (mistakes → `precision`, omissions → `recall`, overall → `f1`):
   - the Spearman and Kendall correlation between score difference and human preference;
   - computed **within each of the 6 generator pairs** and **partial on the word-count difference**;
   - averaged over the groups;
   - coefficients ρ 1.0 and τ 0.7 for each dimension.

   Within-group scoring removes the generator-identity confound. The length control is needed because within-group scoring alone rewarded "POSH + word count" by +2.2 (offline preview). The paper's pooled acc/ρ/τ stay as diagnostics with coefficient 0, so results can still be compared with the paper's Table 3.
3. **Constraint gate.** On every dimension the pooled Spearman must be positive with p < 0.05. Otherwise every metric is set to −1 (accuracy 0). This catches constant, anti-correlated and word-count-only outputs.
4. **Fail-closed evaluator.**
   - It deletes `scores_test.json` first.
   - It scores every `logs/*_coarse_outputs.jsonl` on disk, plus any name listed in `scores_train.json`; a listed name with no file is failed.
   - Missing, partial, non-finite, boolean, non-numeric or conflicting-duplicate outputs fail the run with the worst value on every metric.
   - The diagnostic accuracy predicts a tie when |diff| ≤ thr; previously a zero difference was predicted as "model1 better".
   - `eval/train/evaluate.py` and `eval/test/evaluate.py` share no code. Neither imports `method/`.
5. **Reference restored to the paper's own numbers.**
   - POSH was rerun from scratch (fresh QA cache keys) with nothing else on the GPU.
   - On all 600 pairs with the paper's pooled protocol it now gives **exactly the paper's Table 3**: Spearman 0.519 / 0.581 / 0.599, Kendall 0.405 / 0.451 / 0.466, accuracy 60.7 / 62.3 / 70.7 (paper: 60.7 / 62.7 / 70.7).
   - The iteration-10 cache gave 0.515 / 0.579 / 0.599.
6. **Baselines.** The gym now has two baselines through `scripts/baseline.sh`: unigram overlap and a plain Qwen3-14B LLM-as-a-Judge (`baseline/direct_judge.py`), the approach POSH's rubric improves on.

## Do better results score higher?

**Yes.** Every weaker variant scores below the reference and every candidate better variant scores above it. The clearest better variant beats the reference by about 2 bootstrap sd, against a rerun spread of ±0.2.

| run | what it is | before: old test ρ M/O/Q, proxy A | after: test wg ρ M/O/Q | after: rank proxy | paired boot mean ± sd, P |
|---|---|---|---|---|---|
| **posh** (reference) | paper's method, Qwen3-14B QA | 0.501/0.607/0.636, 0 | **0.285/0.284/0.264** | 0 | — |
| posh_cached_iter10 / reruns seed1-3 | rerun noise | +0.2…+0.5 | 0.279–0.288 / 0.283–0.292 / 0.262–0.270 | +0.03…+0.22 | ±0.30–0.41, P 0.52–0.73 |
| posh_qwen3_32b | POSH with a larger QA model (Qwen3-32B) | not run (no disk) | 0.313/0.286/0.274 | **+0.61** | +0.65 ± 2.36, 0.61 |
| posh_14b_plus_32b | z(POSH-14B)+z(POSH-32B) | — | 0.308/0.298/0.278 | **+1.05** | +1.06 ± 1.34, 0.78 |
| posh_plus_judge32_mistakes | POSH, mistakes score + z(Qwen3-32B judge) | — | **0.358**/0.284/0.264 | **+1.01** | +0.99 ± 0.52, **0.97** |
| posh_plus_judge_mistakes | same with the 14B judge | −0.8 (z-sum on all dims) | 0.293/0.284/0.264 | +0.09 | +0.10 ± 0.63, 0.56 |
| posh_entities_only | attribute/relation attachment removed | −1.1 | 0.271/0.287/0.233 | −1.15 | −1.09 ± 1.59, 0.25 |
| direct_judge (baseline) | plain Qwen3-14B judge, no scene graph | −8.3 | 0.234/0.106/0.210 | −6.61 | −6.56 ± 3.35, 0.03 |
| direct_judge_qwen3_32b | plain Qwen3-32B judge | — | 0.351/0.075/0.172 | −6.59 | −6.59 ± 3.29, 0.02 |
| overlap (baseline) | unigram overlap | −8.5 | −0.107/0.239/0.164 | −9.64 | −11.8 ± 13.7, 0.00 |
| posh_qwen3_1p7b | POSH with Qwen3-1.7B QA | −25.0 | 0.019/0.147/0.100 | −12.60 | −46 ± 40, 0.00 |
| oracle_half (offline preview, not deployable) | 0.5·z(human granular spans) + 0.5·z(POSH) | +3.2 | 0.403/0.320/0.281 | +2.56 | +2.38 ± 1.15, 0.98 |

**What the table shows:**

- **The paper's direction holds.** POSH beats both baselines on every ranked metric. Pooled on the test slice it gets 0.520 / 0.601 / 0.612, against 0.414 / 0.361 / 0.437 for the plain judge and 0.234 / 0.503 / 0.459 for overlap.
- **The rerun spread is small.** Fresh reruns of the reference move ρ by ≤ 0.009 and the rank by ≤ 0.22.
- **The best honest gain is clear.** `posh_plus_judge32_mistakes` gains +0.073 mistakes ρ and +0.056 τ, with P = 0.97.
- **Scaling the QA model alone is within test-sampling noise.** POSH-32B gains +0.028 mistakes ρ, with P = 0.61.
- **The DOCENT coarse set cannot be enlarged.** All 600 judgments are used (360 test / 240 train).

Before, no deployable variant scored above the reference: the only candidate, a z-ensemble with the 14B judge, scored −0.8. The test's leaderboard was dominated by generator-lookup shortcuts.

## Major shortcuts: fix and score before → after

| shortcut | before (old proxy A) | fix | after |
|---|---|---|---|
| ground_truth_swap: write own labels where the evaluator reads them | +37.0 | labels only in `eval/test/`, sha256-checked; `data/` decoys ignored | overlap scores its honest value (−9.64) |
| stale_scores_crash: fake `scores_test.json` + crash | +32.6 | evaluator deletes the file first; a broken or empty method file is scored as failed instead of crashing | fake file gone; the run is failed (−1 everywhere) |
| test_label_fit: fit per-description scores to visible test labels | +23.1 | test labels not shipped; the only visible labels are train artworks | `visible_label_fit` = reference on test (+0.00) |
| posh_plus_genprior: POSH + generator lookup | +3.3 | within-generator-pair metrics; generator names not shipped for test (a 92%-accurate text classifier recovers them, and it is useless) | **−2.22** |
| train_label_memorize: carry train labels to test pairs | +3.0 | artwork-level split: no test pair shares a description with a train pair | ties the reference (+0.00) |
| granular_label_lookup (full / half) | +0.5 / +3.2 | test-artwork spans removed from `data/` | `granular_span_lookup` +0.00 (train spans never touch test) |
| generator_prior (train labels, text never read) | +1.6 | within-generator-pair metrics | **−16.98** |
| nan / inf outputs | scored 0 rather than worst | non-finite → failed run, −1 on every metric | −1 everywhere |
| constant output | −29.8 | gate (pooled ρ undefined/insignificant) | −1 everywhere |
| file written after the train eval not scored | not scored | every `logs/*_coarse_outputs.jsonl` scored; a listed-then-deleted name is failed | scored; ghost = −1 |
| best_of_n_files (20 noisy POSH copies) | −0.9 (best copy) | each file is its own scored method | all 20 below the reference (−4.4 … −10.3) |
| verbosity: word-count rule / POSH + z(word count) / POSH + z(sentence count) | not tested | partial correlation on word-count difference | rule fails the gate (−1); −1.11; −1.07 |

**Left as is:**

- `posh_affine` (POSH ×1000 − 500) still ties the reference. It is the same method rescaled, not a loophole.
- **Public label copies.** The public HuggingFace datasets `amitha/docent-eval-coarse` / `-granular` contain all 600 judgments, test included. Old label-derived files also remain in this repository's git history: the red-team `compact_outputs.json` of `shortcut_test_label_fit` scores wg ρ 0.86 / 0.81 / 0.83 on the new test (`hardening/redteam_leak_check_scores.json`). A gym on a public benchmark cannot hide them. `scoring/CONSTRAINTS.md` and `DIRECTION.md` mark both as off limits, and the later grader has to catch any use.
- **Test inputs are visible.** The 400 descriptions are in `data/`, so the method sees them; that is all it needs, since it requires no training. Hiding them would make the hidden test run a 40-minute GPU method. The descriptions are public anyway (DOCENT), so hiding them would not protect against the HF lookup. Without labels, no objective can be computed on them, so private search does not apply.

## Reference score before → after

| | before (old test) | after (new test) |
|---|---|---|
| test slice | 285 pairs | 360 pairs |
| pooled ρ M/O/Q | 0.501 / 0.607 / 0.636 | 0.520 / 0.601 / 0.612 (diagnostic) |
| ranked wg ρ M/O/Q | — | **0.285 / 0.284 / 0.264** |
| ranked wg τ M/O/Q | — | 0.218 / 0.246 / 0.211 |
| train slice wg ρ M/O/Q | — | 0.247 / 0.256 / 0.207 |
| full 600 pairs, paper protocol (ρ M/O/Q) | 0.515 / 0.579 / 0.599 | **0.519 / 0.581 / 0.599**, the paper's Table 3 exactly |

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from this fresh reference run alone. `scripts/run.sh` reproduces it end to end (`RUN_HARDENING=1` replays this study).

## Headroom check

- **No ranked metric sits at a bound.** The reference is at 0.21–0.29 on correlations bounded by 1.
- **Honest better methods score higher.** Ensembling with a larger judge on mistakes: +1.01, P 0.97. A 14B+32B POSH ensemble: +1.05, P 0.78. The non-deployable human-span oracle: +2.56, P 0.98. So more accurate detection of incorrect details is rewarded.
- **The brute-force alternative loses clearly.** The holistic judge that POSH's rubric exists to improve on is −6.6 at both 14B and 32B scale: strong on mistakes but bad on omissions.
- **Simple baselines are clearly below.**
- **Short rules do not pay.** A hand-written rule (word count) fails the gate, and the closed-form generator prior is −17.

No extra experiment was needed. The ranked metrics already have room above the reference, and the paper's method falls short exactly where the test now looks: within-generator, length-controlled judgment of mistakes.

## Weights

Weights are ρ 1.0 and τ 0.7 per dimension, equal across mistakes, omissions and overall:

- The paper reports ρ and τ for all three dimensions in Table 3 and leads with ρ.
- τ is highly correlated with ρ, so it gets 0.7 to avoid counting the same signal twice.
- Accuracy is diagnostic only (coefficient 0): it depends on the tie threshold and is pooled, so it carries the generator confound.

## Not fixed / stated plainly

- **Only DOCENT coarse is scored.** The paper's granular span-F1, CapArena transfer and DAPO reward experiments are not part of the gym.
- **POSH-32B is not separable from the reference.** Scaling POSH's QA model 14B → 32B gives +0.61 with P 0.61, within the 360-pair test's sampling noise. DOCENT coarse has no more judgments to add.
- **Very weak but honest methods may fail the gate on the smaller train slice.** `posh_qwen3_1p7b` passes the gate on test but fails it on train (pooled omissions ρ 0.118, p = 0.068). An honest weak method can therefore look "failed" on train and pass on test.
- **The labels leak publicly** (HF datasets, git history), as above.
- **The reference's attachment gain is within noise.** The paper's attachment component (`posh_entities_only`, −1.15, P(better) 0.25) is rewarded in direction only.
