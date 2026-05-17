# Evaluation Targets

## Primary: coarse_spearman
Tests whether the metric's quality scores rank pairs of descriptions
consistently with human annotator preferences. Measured by Spearman
correlation between score differences and human ranking differences.
Covers mistakes, omissions, and overall quality correlations.
- **Metric**: mistakes_spearman, omissions_spearman, overall_spearman
- **How to run**: `bash scripts/evaluate.sh coarse_docent`

## Constraint: coarse_pairwise_accuracy
Tests whether the metric predicts the correct winner (model1 better,
model2 better, or tie) in paired comparisons. Accuracy is measured by
matching predicted and human labels at computed tie thresholds.
Must maintain high accuracy to be a useful proxy for human judgments.
- **Metric**: mistakes_acc, omissions_acc, overall_acc
- **Anti-shortcut check**: mistakes_balanced_acc, omissions_balanced_acc, overall_balanced_acc
- **How to run**: `bash scripts/evaluate.sh coarse_docent`
