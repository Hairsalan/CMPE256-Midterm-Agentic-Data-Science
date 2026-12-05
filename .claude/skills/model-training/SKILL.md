---
name: model-training
description: Train and cross-validate the Adult Income candidate models (DummyClassifier baseline, LogisticRegression, RandomForest) with the shared preprocessing Pipeline and StratifiedKFold(5, shuffle=True, random_state=42) on the training split, and confirm the results reproduce exactly. Use when training models or re-running the model comparison.
---

# Model Training (cross-validation on the training split)

## Purpose

Fit every candidate model through the same preprocessing Pipeline under stratified 5-fold
cross-validation, using the training split only, and verify that the run is reproducible.

## When to use

- After preprocessing has been verified (`model-preprocessing`).
- To regenerate the model comparison after any code or data change.
- To confirm previously reported metrics are genuine (re-run and compare).

## Required inputs

- Preprocessing decisions (feature engineer's handoff)
- `src/adult_income/models.py` (`candidate_models`, `make_cv`, `SCORING`)
- `src/adult_income/train.py` (Phase 2 training workflow)
- `data/splits/train.csv` (checksum-verified before use)

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/model-training/scripts/reproduce_cv.py`
   (about a minute). It re-runs Phase 2 cross-validation and rewrites
   `reports/phase2_model_comparison.{md,csv}`, `reports/phase2_cv_folds.csv` and
   `configs/phase2_model_configs.json`.
2. Open `reports/phase3/training_run.json`:
   - `outputs_identical_to_previous` should be all `true`;
   - `max_abs_metric_difference_vs_previous` should be `0.0`.
   Any difference means results are not reproducible — report it, do not hide it.
3. Record `cv_mean` and `cv_std` for each model exactly as written.
4. Confirm `configs/phase2_model_configs.json` records features, preprocessing, model
   parameters, CV settings, library versions and the training-file SHA-256.

## Expected outputs

- `reports/phase3/training_run.json` (stamped `"skill": "model-training"`)
- Regenerated Phase 2 comparison files and model configuration (identical if reproducible)

## Validation checks

- Three models trained: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`.
- Five folds per model; all six metrics present with mean and std.
- Every model with randomness uses `random_state=42`; the CV splitter is stratified and seeded.
- Re-running produces identical metrics.

## Data leakage precautions

- Train and validate on `data/splits/train.csv` only. Never load, fit on, predict on or score
  `holdout.csv` during model development.
- Preprocessing must be inside the Pipeline passed to `cross_validate`, so it is refit on
  each training fold. Do not pre-transform `X` before cross-validation.
- Do not tune hyperparameters or the decision threshold on anything except training-fold
  validation results (and never on the holdout).
- Never edit, round or "correct" metric values by hand; only report script output.

## Reuses

`adult_income.train.main` (Phase 2 workflow), `adult_income.models`, `adult_income.features`.
