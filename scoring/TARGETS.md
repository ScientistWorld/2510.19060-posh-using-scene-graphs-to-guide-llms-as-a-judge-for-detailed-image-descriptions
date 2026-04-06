# Evaluation Targets

## Primary: granular_mistakes_f1
Tests how well the metric identifies textual spans in a generated description
that contain mistakes. Measured as macro-averaged F1 at the optimal alerting
threshold, against human-annotated mistake spans.
- **Metric**: mistakes_f1 (higher is better)
- **How to run**: `python eval/evaluate_posh.py --experiment granular_docent`

## Primary: granular_omissions_f1
Tests how well the metric identifies textual spans in the expert reference
that were omitted from the generated description. Measured as macro-averaged
F1 at the optimal alerting threshold, against human-annotated omission spans.
- **Metric**: omissions_f1 (higher is better)
- **How to run**: `python eval/evaluate_posh.py --experiment granular_docent`

## Primary: coarse_spearman
Tests whether the metric's quality scores rank pairs of descriptions
consistently with human annotator preferences. Measured by Spearman
correlation between score differences and human ranking differences.
Covers mistakes, omissions, and overall quality correlations.
- **Metric**: mistakes_spearman, omissions_spearman, overall_spearman
- **How to run**: `python eval/evaluate_posh.py --experiment coarse_docent`

## Constraint: coarse_pairwise_accuracy
Tests whether the metric predicts the correct winner (model1 better,
model2 better, or tie) in paired comparisons. Accuracy is measured by
matching predicted and human labels at computed tie thresholds.
Must maintain high accuracy to be a useful proxy for human judgments.
- **Metric**: mistakes_accuracy, omissions_accuracy, overall_accuracy
- **How to run**: `python eval/evaluate_posh.py --experiment coarse_docent`

## Robustness: caparena_correlation
Tests whether the metric's ranking ability generalizes to web imagery
captions (CapArena benchmark), not just fine-art descriptions. Measured
by Spearman correlation between predicted Elo and human Elo ratings
across captioning models.
- **Metric**: model_spearman, model_kendall
- **How to run**: `python eval/evaluate_posh.py --experiment coarse_caparena`
