# Paper's Method

## Key Contribution

POSH (Precision and Omission Score for Humans) is a reference-based metric for detailed image description evaluation that produces both granular (localized text spans) and coarse (aggregated) scores for mistakes and omissions. It uses scene graphs as structured rubrics to guide an LLM-as-Judge, combining the precision of structured representations with the flexibility of LLM-based evaluation.

## Approach

POSH evaluates detailed descriptions in three steps:

**Step 1: Scene Graph Extraction**
- Parse each text (generation and reference) with spaCy dependency parsing
- Perform coreference resolution with Maverick
- Extract entities (objects), attributes (adjectives, modifiers), and relations (verbs, prepositional phrases)
- Preserve object attachments (which attribute/relation belongs to which object)

**Step 2: Granular QA Scoring**
- For each scene graph component (entity, attribute, relation), generate a templated QA question
- Use an LLM to score how well each component is described in the other text
- For entities, try multiple unique identifiers (class name, attributes, relations) and pick the highest-scoring one
- Score range: 1 (absent) to 5 (explicit and unambiguous)
- Threshold of 2 for entity presence detection

**Step 3: Coarse Score Aggregation**
- Mistakes (precision) = mean score of generation components found in reference
- Omissions (recall) = mean score of reference components found in generation
- F1 = 2 × (precision × recall) / (precision + recall)

## Main Claims

1. **POSH outperforms existing replicable metrics** on DOCENT (Spearman ρ +0.11 for mistakes, +0.07 for omissions over next best)
2. **POSH surpasses GPT4o-as-a-Judge** on DOCENT while being perfectly replicable
3. **POSH is robust** to image type, performing well on CapArena (web imagery)
4. **POSH is interpretable** — coarse scores are grounded in granular span-level scores
5. **POSH is an effective reward function** — DAPO with POSH outperforms SFT on DOCENT
