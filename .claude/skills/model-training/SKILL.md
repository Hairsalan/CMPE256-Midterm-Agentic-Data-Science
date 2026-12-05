---
name: model-training
description: Train and cross-validate the Adult Income candidate models (DummyClassifier baseline, LogisticRegression, RandomForest) with the shared preprocessing Pipeline and grouped StratifiedGroupKFold(5, shuffle=True, random_state=42) on the training split, so identical records never cross folds, on seven metrics; verify fold integrity and that results reproduce exactly. Use when training models or re-running the model comparison.
---

# Model Training (grouped cross-validation on the training split)

## Purpose

Fit every candidate model through the same preprocessing Pipeline under grouped, stratified
5-fold cross-validation, using the training split only. Identical records (duplicate groups) always
stay in the same fold. Verify fold integrity and that the run is reproducible.

## When to use

- After preprocessing has been verified (`model-preprocessing`).
- To regenerate the model comparison after any code or data change.
- To confirm previously reported metrics are genuine (re-run and compare).

## Required inputs

- Preprocessing decisions (feature engineer's handoff)
- `src/adult_income/models.py` (`candidate_models`, `make_grouped_cv`, `FINAL_SCORING`)
- `src/adult_income/final.py` (`run_grouped_cv`) and `split.py` (`duplicate_group_ids`)
- `data/splits/train.csv` (checksum-verified before use)

## Steps

1. Run from the project root (about one minute):
   `.venv/Scripts/python.exe .claude/skills/model-training/scripts/run_grouped_cv.py`
   It writes `reports/phase4_model_comparison.csv`, `reports/phase4_cv_folds.csv`,
   `reports/phase4_cv_fold_distribution.csv` and `reports/phase4/grouped_cv_run.json`.
2. In `grouped_cv_run.json` confirm `all_checks_passed` is `true`:
   - `no_group_crosses_folds` and `every_group_in_exactly_one_validation_fold`;
   - `group_ids_not_in_model_features` (groups are passed to the splitter only);
   - `fold_positive_rates_within_1pp`.
   Report `n_groups`, `duplicate_groups`, `conflicting_label_groups` and the per-fold class
   distribution (`fold_distribution`).
3. Re-run step 1 once: `outputs_identical_to_previous_run` must be all `true`.
4. Record mean ± std of all seven metrics for each model exactly as written in the CSV.
5. Optional, historical: `.venv/Scripts/python.exe .claude/skills/model-training/scripts/reproduce_cv.py`
   re-runs the superseded Phase 2 ungrouped comparison and confirms it still reproduces.

## Expected outputs

- `reports/phase4/grouped_cv_run.json` (stamped `"skill": "model-training"`)
- Grouped comparison CSVs (per-model mean/std, per-fold scores, fold class distribution)

## Validation checks

- Three models trained: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`.
- Five grouped folds; zero duplicate groups crossing a train/validation boundary.
- Seven metrics (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision)
  with mean and std; `random_state=42` everywhere; re-running gives identical files.
- A grouped splitter without groups raises an error: there is no silent fallback to ungrouped folds.

## Data leakage precautions

- Train and validate on `data/splits/train.csv` only. Never load, fit on, predict on or score the
  holdout during model development.
- Preprocessing stays inside the Pipeline passed to `cross_validate`, refit on each training fold.
- Group ids come from the 14 original attributes (target and provenance excluded) and are never
  model features.
- Do not tune on anything except training-fold validation results. Never edit metric values by hand.

## Reuses

`adult_income.final.run_grouped_cv`, `adult_income.models`, `adult_income.split.duplicate_group_ids`.
