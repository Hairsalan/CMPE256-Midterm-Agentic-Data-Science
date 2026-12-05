# Phase 2: Model Comparison — Stratified 5-Fold Cross-Validation

Data: `data/splits/train.csv` only (39,073 rows, SHA-256 `7dbe6a0e0a88016c…` verified against `data/checksums.json`). The holdout split was **not** read or evaluated.

Cross-validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Every model uses the same preprocessing Pipeline, refit on each training fold. Values are mean ± standard deviation across the 5 validation folds. Precision, recall and F1 use the 0.5 threshold.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.7607 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.2393 ± 0.0000 |
| LogisticRegression | 0.8528 ± 0.0030 | 0.7356 ± 0.0087 | 0.6009 ± 0.0049 | 0.6615 ± 0.0062 | 0.9063 ± 0.0010 | 0.7670 ± 0.0023 |
| RandomForestClassifier | 0.8495 ± 0.0030 | 0.7114 ± 0.0092 | 0.6241 ± 0.0109 | 0.6649 ± 0.0071 | 0.8968 ± 0.0013 | 0.7545 ± 0.0076 |

## Model selection

**Best model: LogisticRegression** (selected on mean cross-validated ROC-AUC, checked against average precision).

- ROC-AUC: LogisticRegression 0.9063 vs RandomForestClassifier 0.8968 (difference +0.0096; largest fold std 0.0013, so the gap is 7.5× the fold-to-fold variation).
- Average precision: LogisticRegression 0.7670 vs RandomForestClassifier 0.7545 (difference +0.0125) — **agrees** with the ROC-AUC ranking.
- Both trained models far exceed the DummyClassifier baseline (ROC-AUC 0.5000, average precision 0.2393 = the positive-class rate).
- The baseline's accuracy is 0.7607 while its recall, precision and F1 are 0: it never predicts >50K. This is why accuracy alone is not used for selection.
- At the 0.5 threshold, RandomForestClassifier has the higher F1 (0.6649 vs 0.6615; difference 0.0034, within one fold std of 0.0071). Recall: LogisticRegression 0.6009, RandomForestClassifier 0.6241; precision: LogisticRegression 0.7356, RandomForestClassifier 0.7114. These depend on the threshold, so they are not used for selection.
- Overfitting check, LogisticRegression: train ROC-AUC 0.9077 vs validation 0.9063 (gap +0.0013).
- Overfitting check, RandomForestClassifier: train ROC-AUC 0.9968 vs validation 0.8968 (gap +0.1000).

Why ROC-AUC and average precision: both use the predicted probabilities and do not depend on the 0.5 decision threshold. ROC-AUC measures how well the model ranks >50K above <=50K; average precision focuses on the positive (minority) class, which matters with about 24% positives. The decision threshold will be chosen from out-of-fold training predictions in a later phase, never on the holdout.

Caveat: all models use default hyperparameters in this phase. The RandomForest's large gap between training and validation ROC-AUC shows it overfits with unlimited tree depth, so this comparison is between untuned models; tuning (inside cross-validation) may change the ranking.

Per-fold scores: `reports/phase2_cv_folds.csv`. Configurations: `configs/phase2_model_configs.json`.
