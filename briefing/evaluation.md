# Evaluation Protocol

## Metrics

### Granular Evaluation (Table 2)
Evaluates whether a metric can localize specific text spans as mistakes (in the generation) or omissions (in the reference).

- **Mistakes F1**: Macro-averaged F1 score for identifying spans containing incorrect details in a generated description
- **Omissions F1**: Macro-averaged F1 score for identifying spans in the reference that are missing from the generation
- Evaluation on DOCENT with 300 granular judgments across 75 images
- Reported numbers are maximum F1 across all alerting thresholds

### Coarse Evaluation on DOCENT (Table 3)
Evaluates whether a metric's scores correctly rank generation pairs relative to human pairwise rankings.

- **Accuracy**: Whether the metric picks the correct winner (or "tie") in each judged pair
- **Spearman ρ**: Spearman rank correlation between metric score differences and human ranking scores
- **Kendall τ**: Kendall's tau correlation between metric score differences and human ranking scores
- Three dimensions: mistakes (precision), omissions (recall), overall quality
- Evaluation on 600 paired generations with coarse judgments from art history students

### Coarse Evaluation on CapArena (Table 3, paper-reported only)
Evaluates robustness on web imagery (3,361 images, 5,599 judged pairs).
The paper reports this benchmark in `scoring/reference.json`, but this
workspace's runnable reproduction targets DOCENT coarse first. CapArena is
not included in `scripts/evaluate.sh` in the current packaged run.

- **Caption-level accuracy**: Whether the metric picks the correct winner in each judged pair
- **Model-level correlations**: Spearman ρ and Kendall τ between model ELO rankings derived from metric scores and human judgments

## Baselines and Targets

| Method | Granular Mistakes F1 | Granular Omissions F1 |
|--------|---------------------|----------------------|
| Random | ~0.50 | ~0.50 |
| 4GramEmbed | 0.483 | 0.641 |
| SGEmbed | 0.514 | 0.658 |
| **POSH** | **0.580** | **0.680** |

| Method | DOCENT Mistakes ρ | DOCENT Omissions ρ | DOCENT Overall ρ | CapArena Model ρ |
|--------|------------------|-------------------|-----------------|-----------------|
| SPICE | 0.308 | 0.464 | 0.458 | 0.275 |
| CAPTURE | 0.259 | 0.447 | 0.453 | 0.613 |
| GPT4o | 0.484 | 0.380 | 0.510 | 0.890 |
| **POSH** | **0.519** | **0.581** | **0.599** | **0.931** |

## Evaluation Protocol

1. **Granular evaluation**: Load DOCENT granular judgments. For each generation-reference pair, compute predicted error spans. Compare against human-annotated error spans using macro F1 at optimal threshold.
2. **Coarse evaluation on DOCENT**: Load DOCENT coarse judgments. For each judged pair, compute metric scores. Evaluate pairwise accuracy, Spearman ρ, and Kendall τ with human rankings. This is the current runnable scoring target.
3. **CapArena extension**: The paper also evaluates transfer to web imagery. This remains a paper-reported target for future expansion rather than part of the current runnable scoring suite.
