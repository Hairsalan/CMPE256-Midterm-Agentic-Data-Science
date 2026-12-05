# Phase 4: Final Holdout Evaluation (single authorized access)

Model: **LogisticRegression** fit on the complete training split (39,073 rows). Decision threshold: **0.35**, selected from grouped out-of-fold training predictions before the holdout was opened. Nothing was tuned on the holdout.

- Holdout access: exactly one, at 2026-12-05T05:46:18+00:00, authorized by `reports/phase4/04_critic_pre_holdout.md` (verdict GO). Log: `reports/phase4/holdout_access_log.json`.
- Holdout SHA-256 recorded `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9`, observed `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9` (match).
- Rows 9,769; >50K 2,338. All numbers below are computed from the saved predictions `reports/phase4_holdout_predictions.csv` (SHA-256 `22ebdac031f8138d…`).

## Metrics

| Metric | Holdout | 95% bootstrap CI | Training OOF (same threshold) |
|---|---:|---:|---:|
| Accuracy | 0.8347 | 0.8273 – 0.8421 | 0.8418 |
| Balanced accuracy | 0.7959 | 0.7856 – 0.8059 | 0.8067 |
| Precision | 0.6364 | 0.6172 – 0.6555 | 0.6486 |
| Recall | 0.7216 | 0.7026 – 0.7398 | 0.7394 |
| F1 | 0.6763 | 0.6608 – 0.6910 | 0.6911 |
| ROC-AUC | 0.9011 | 0.8944 – 0.9074 | 0.9062 |
| Average precision | 0.7543 | 0.7377 – 0.7701 | 0.7664 |

Bootstrap: 1000 resamples of the saved predictions (percentile, seed 42).

## Confusion matrix

| | Predicted <=50K | Predicted >50K |
|---|---:|---:|
| **Actual <=50K** | 6,467 (TN) | 964 (FP) |
| **Actual >50K** | 651 (FN) | 1,687 (TP) |

## Subgroup results (same threshold 0.35)

`sex` and `race` are not model features; they are used here only for evaluation. Groups with fewer than 100 holdout rows are marked * and their estimates are unstable.

| Attribute | Group | n | >50K | Base rate | Selection rate | Precision | Recall (TPR) | FPR | F1 | ROC-AUC | Balanced acc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sex | Female | 3,248 | 341 | 0.105 | 0.109 | 0.609 | 0.630 | 0.047 | 0.620 | 0.934 | 0.792 |
| sex | Male | 6,521 | 1,997 | 0.306 | 0.352 | 0.641 | 0.737 | 0.183 | 0.685 | 0.874 | 0.777 |
| race | Amer-Indian-Eskimo * | 84 | 9 | 0.107 | 0.167 | 0.500 | 0.778 | 0.093 | 0.609 | 0.905 | 0.842 |
| race | Asian-Pac-Islander | 304 | 93 | 0.306 | 0.322 | 0.704 | 0.742 | 0.137 | 0.723 | 0.879 | 0.802 |
| race | Black | 973 | 127 | 0.131 | 0.129 | 0.619 | 0.614 | 0.057 | 0.617 | 0.940 | 0.779 |
| race | Other * | 72 | 11 | 0.153 | 0.125 | 0.778 | 0.636 | 0.033 | 0.700 | 0.933 | 0.802 |
| race | White | 8,336 | 2,098 | 0.252 | 0.288 | 0.635 | 0.727 | 0.141 | 0.678 | 0.896 | 0.793 |
| age_band | 17-24 | 1,703 | 20 | 0.012 | 0.018 | 0.387 | 0.600 | 0.011 | 0.471 | 0.917 | 0.794 |
| age_band | 25-34 | 2,468 | 406 | 0.165 | 0.194 | 0.554 | 0.655 | 0.104 | 0.600 | 0.903 | 0.776 |
| age_band | 35-44 | 2,466 | 833 | 0.338 | 0.345 | 0.701 | 0.717 | 0.156 | 0.709 | 0.879 | 0.780 |
| age_band | 45-54 | 1,724 | 677 | 0.393 | 0.433 | 0.673 | 0.743 | 0.233 | 0.706 | 0.841 | 0.755 |
| age_band | 55-64 | 966 | 316 | 0.327 | 0.408 | 0.619 | 0.772 | 0.231 | 0.687 | 0.856 | 0.771 |
| age_band | 65+ | 442 | 86 | 0.195 | 0.333 | 0.442 | 0.756 | 0.230 | 0.558 | 0.868 | 0.763 |

Machine-readable results: `reports/phase4_holdout_metrics.json`, `reports/phase4_holdout_subgroups.csv`.

## Supervisor addendum (added after generation; no holdout re-read)

The script-generated sections above are unchanged. This addendum responds to the post-holdout critic's non-blocking finding 1 (`reports/phase4/06_critic_post_holdout.md`).

**DummyClassifier baseline on the holdout.** `DummyClassifier(strategy="most_frequent")` fit on the training split predicts the training prior 9,349 / 39,073 = 0.2393 for every row. This makes its holdout result a function of the labels alone. It was derived from `y_true` in the saved predictions file with `adult_income.evaluation.classification_metrics` at the same threshold 0.35, without re-reading the holdout:

| Metric | DummyClassifier | LogisticRegression (above) |
|---|---:|---:|
| Accuracy | 0.7607 | 0.8347 |
| Balanced accuracy | 0.5000 | 0.7959 |
| Precision | 0.0000 | 0.6364 |
| Recall | 0.0000 | 0.7216 |
| F1 | 0.0000 | 0.6763 |
| ROC-AUC | 0.5000 | 0.9011 |
| Average precision | 0.2393 | 0.7543 |

Dummy confusion matrix: TN 7,431, FP 0, FN 2,338, TP 0. It predicts no positives because 0.2393 < 0.35, and any threshold above the prior gives the same result.

**Fairness note.** `sex` and `race` are not features, but `relationship` (Cramér's V with sex 0.6476) and `native-country` (with race 0.4049) carry much of their information (`reports/phase4/feature_audit.json`). At the shared threshold the false-positive rate is 0.183 for men and 0.047 for women, and about 0.23 for every age band from 45 up. The selection rate for 65+ (0.333) is well above its base rate (0.195). These are descriptive findings. Nothing was tuned in response to them, and race groups with fewer than 100 rows have no confidence intervals.
