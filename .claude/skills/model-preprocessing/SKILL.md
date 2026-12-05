---
name: model-preprocessing
description: Build and verify the scikit-learn preprocessing Pipeline for Adult Income (ColumnTransformer with SimpleImputer + StandardScaler for numeric features and SimpleImputer + OneHotEncoder with rare-category grouping for categoricals), proving on real grouped CV folds (duplicate groups kept together) that everything is learned from training folds only. Use when creating, changing or reviewing preprocessing.
---

# Model Preprocessing Pipeline

## Purpose

Guarantee that every learned preprocessing step lives inside the model `Pipeline`, so it is
refit on each cross-validation training fold, and that the output is complete (no missing
values), correctly encoded, and blind to excluded columns.

## When to use

- After `feature-engineering` has fixed the feature lists.
- Whenever imputation, scaling or encoding is created or changed.
- When asked to prove preprocessing does not leak across folds.

## Required inputs

- Feature decisions (feature engineer's summary or `reports/phase4/feature_audit.json`)
- Pipeline code: `src/adult_income/features.py` (`build_preprocessor`, `build_pipeline`)
- `data/splits/train.csv`

## Current design (Phase 2, unchanged)

| Feature type | Steps (inside `ColumnTransformer`) |
|---|---|
| Numeric: `age`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week` | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| Categorical: `workclass`, `marital-status`, `occupation`, `relationship`, `native-country` | `SimpleImputer(strategy="constant", fill_value="Missing")` → `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` |
| Everything else | dropped (`remainder="drop"`) |

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/model-preprocessing/scripts/check_preprocessing.py`
2. In `reports/phase4/preprocessing_check.json` confirm `all_checks_passed` is `true`, then
   check per fold:
   - `scaler_mean_equals_fold_train_mean` (scaling learned from the fold, not all data);
   - `infrequent_matches_fold_counts` (rare categories decided per fold);
   - `validation_output_has_no_nan`, `missing_category_encoded`;
   - `excluded_columns_have_no_effect` (changing `sex`, `race`, `fnlwgt`, `row_id`, `source`
     leaves the output identical).
3. Confirm `structure_checks.all_models_use_pipeline_with_preprocess_first`.
4. Record the preprocessing decisions for the modeling agent: the exact steps above, why
   (`Missing` category because missingness is informative; rare grouping; scaling for
   logistic regression), and that all models share the same preprocessing.

## Expected outputs

- `reports/phase4/preprocessing_check.json` (stamped `"skill": "model-preprocessing"`)
- A preprocessing-decision summary for the modeling agent.

## Validation checks

- All per-fold checks above are `true` for all 5 folds.
- Infrequent categories differ between folds where fold counts differ (evidence of per-fold
  fitting), and always match that fold's own counts.

## Data leakage precautions

- Never call `fit` or `fit_transform` on the full dataset, and never before the split or
  outside the Pipeline. The only acceptable pattern is `Pipeline([("preprocess", ...), ("model", ...)])`
  passed to cross-validation.
- Never compute imputation values, scaling statistics or category lists in advance and
  hard-code them.
- Unseen categories at prediction time must map to the infrequent bucket, not raise errors
  or be silently dropped in a way that changes rows.

## Reuses

`adult_income.features` (`build_preprocessor`, `build_pipeline`, feature lists),
`adult_income.models` (`candidate_models`, `make_grouped_cv`), `adult_income.split.duplicate_group_ids`.
