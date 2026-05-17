# Scientist Constraints

## Model
The scientist must use Qwen3-14B as the QA scorer (loaded from
`/home/user/checkpoints/Qwen3-14B`). The paper's contribution is
the scene-graph-guided QA evaluation framework, not the underlying LLM.
Using a different or larger LLM (e.g., GPT-4o, Claude, Llama-3-70B)
would change the evaluation system itself, not demonstrate methodological
improvement. The scientist may modify the QA prompts, question templates,
scoring thresholds, or answer parsing logic.

## Scene Graph Extraction
The scientist must use the provided scene graph extractor (spaCy
`en_core_web_trf` + Maverick coreference model at
`/home/user/checkpoints/maverick-mes-ontonotes`). The contribution
focuses on how scene graphs guide evaluation — switching the extractor
to a different NLP pipeline alters the method's foundation. The scientist
may modify extraction parameters, entity/relation definitions, or
coreference handling logic.

## Data
The scientist must evaluate on the provided DOCENT coarse test set
(`/home/user/data/downloads/docent-eval-coarse/` after `scripts/download.sh`;
this workspace may also contain a local cache at `/home/user/data/docent-eval-coarse/`).
The 600 coarse pairwise judgments
are the held-out test split and must not be used for any tuning, prompt
engineering, or threshold selection.
For CapArena robustness testing, the scientist must use the provided
CapArena annotations (`/home/user/data/corpora/caparena/`).

## Compliance Checklist
- [ ] QA scorer uses Qwen3-14B from the provided checkpoint
- [ ] Scene graph extraction uses spaCy + Maverick from provided checkpoints
- [ ] No external image description datasets used for evaluation
- [ ] DOCENT test split not used for any tuning or calibration
- [ ] Evaluation runs on the full 600 DOCENT coarse pairwise judgments
- [ ] Coarse accuracy and correlation metrics computed as specified
