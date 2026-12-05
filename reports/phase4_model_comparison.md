# Phase 4: Final Model Comparison with Grouped Cross-Validation

Data: `data/splits/train.csv` only (39,073 rows, SHA-256 `7dbe6a0e0a88016c…` verified). The holdout was **not** used for anything in this report.

Cross-validation: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with groups = duplicate_group_ids(): identical values on all 14 original attributes (target `income` and provenance `row_id`/`source` excluded); never a model feature. Each model uses the same preprocessing Pipeline, refit inside every training fold. Values are mean ± standard deviation over the 5 validation folds; threshold metrics in this table use 0.5.

## Fold integrity and class distribution

| Fold | Train rows | Validation rows | Validation >50K | Validation positive rate | Rows in duplicate groups | Groups crossing train/validation |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31,258 | 7,815 | 1,870 | 0.2393 | 19 | 0 |
| 2 | 31,258 | 7,815 | 1,870 | 0.2393 | 17 | 0 |
| 3 | 31,258 | 7,815 | 1,870 | 0.2393 | 18 | 0 |
| 4 | 31,258 | 7,815 | 1,870 | 0.2393 | 18 | 0 |
| 5 | 31,260 | 7,813 | 1,869 | 0.2392 | 16 | 0 |

No duplicate group crosses a train/validation boundary (total crossings: 0); every group sits in exactly one validation fold.

## Model comparison (grouped 5-fold CV)

| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.7607 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.2393 ± 0.0000 |
| LogisticRegression | 0.8526 ± 0.0045 | 0.7659 ± 0.0073 | 0.7355 ± 0.0126 | 0.5996 ± 0.0143 | 0.6606 ± 0.0113 | 0.9063 ± 0.0044 | 0.7667 ± 0.0102 |
| RandomForestClassifier | 0.8506 ± 0.0047 | 0.7744 ± 0.0079 | 0.7129 ± 0.0096 | 0.6284 ± 0.0142 | 0.6680 ± 0.0119 | 0.8958 ± 0.0048 | 0.7531 ± 0.0132 |

## Model selection

**Selected model: LogisticRegression** - highest mean grouped-CV ROC-AUC (0.9063 vs RandomForestClassifier 0.8958; difference +0.0105 = 2.2× the larger fold std). Average precision **agrees** (0.7667 vs 0.7531). It beats the DummyClassifier (ROC-AUC 0.5000, average precision 0.2393, balanced accuracy 0.5000).

- Overfitting check, LogisticRegression: train ROC-AUC 0.9077 vs validation 0.9063 (gap +0.0014).
- Overfitting check, RandomForestClassifier: train ROC-AUC 0.9968 vs validation 0.8958 (gap +0.1010).
- At the default 0.5 threshold RandomForestClassifier is ahead on Balanced acc., Recall, F1. These metrics depend on the threshold (chosen below for the selected model), so they are not the selection criterion.
- Effect of grouping (vs the ungrouped Phase 2 CV): LogisticRegression ROC-AUC 0.906333 → 0.906266; RandomForestClassifier ROC-AUC 0.896751 → 0.895805.

## Decision threshold (training out-of-fold predictions only)

Rule: maximize F1 on pooled grouped out-of-fold training predictions over thresholds 0.01, 0.02, ..., 0.99; ties go to the threshold closest to 0.5. Applied to the LogisticRegression grouped out-of-fold predictions saved in `reports/phase4_oof_predictions.csv` (one score per training row, from the fold model that did not see it).

**Selected threshold: 0.35** (pooled OOF F1 0.6911; 1 grid point(s) at the maximum). At the default 0.5 the pooled OOF F1 is 0.6606.

- Per-fold F1 at 0.35: 0.6910 ± 0.0094 (at 0.5: 0.6606 ± 0.0113); higher in 5 of 5 folds.
- Justification: F1 balances precision and recall for the minority >50K class (about 24% of rows). The 0.5 default ignores the class imbalance and favours precision over recall.

| OOF metric at the selected threshold | Value | At 0.5 |
|---|---:|---:|
| Accuracy | 0.8418 | 0.8526 |
| Balanced acc. | 0.8067 | 0.7659 |
| Precision | 0.6486 | 0.7354 |
| Recall | 0.7394 | 0.5996 |
| F1 | 0.6911 | 0.6606 |
| ROC-AUC | 0.9062 | 0.9062 |
| Avg. precision | 0.7664 | 0.7664 |

OOF confusion matrix at 0.35: TN 25,979, FP 3,745, FN 2,436, TP 6,913.

Frozen configuration: `configs/phase4_final_model.json`. F1 by threshold: `reports/phase4_threshold_curve.csv`. Per-fold scores: `reports/phase4_cv_folds.csv`; fold distribution: `reports/phase4_cv_fold_distribution.csv`.
