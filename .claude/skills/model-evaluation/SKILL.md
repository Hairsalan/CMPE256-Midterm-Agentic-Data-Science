---
name: model-evaluation
description: Evaluate Adult Income cross-validation results - recompute mean and std from per-fold scores, check all six metrics (accuracy, precision, recall, F1, ROC-AUC, average precision), compare against the DummyClassifier baseline, flag overfitting, and select a model by ROC-AUC confirmed by average precision (never by accuracy alone). Use after model training; defines the rules for the later one-time holdout evaluation.
---

# Model Evaluation and Selection

## Purpose

Turn cross-validation results into a defensible model choice, with consistency checks that
the reported numbers really come from the per-fold scores.

## When to use

- After `model-training` has produced `reports/phase2_cv_folds.csv`.
- Whenever a model must be chosen or a comparison table checked.
- In the final phase, for the one-time holdout evaluation (rules below).

## Required inputs

- `reports/phase2_cv_folds.csv` (per-fold train and validation scores)
- `reports/phase2_model_comparison.csv` and `.md`

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py`
2. In `reports/phase3/cv_evaluation.json` confirm every `consistency_checks` entry is `true`
   (all metrics present, 5 folds per model, summary recomputes from folds, report shows mean ± std).
3. Apply the selection rule: highest mean CV **ROC-AUC**, confirmed by **average precision**.
   Report `selected_model`, `runner_up`, `roc_auc_gap` and the gap in fold-std units.
   If average precision disagrees, say the choice is uncertain.
4. Check `beats_baseline`: every candidate must beat the DummyClassifier on ROC-AUC and
   average precision.
5. Report threshold-dependent metrics honestly: `f1_leader_at_0_5_threshold` may differ from
   the selected model — state it.
6. Report `overfitting_warnings` with the train-minus-validation ROC-AUC gaps.

## Expected outputs

- `reports/phase3/cv_evaluation.json` (stamped `"skill": "model-evaluation"`)
- A model-selection summary: chosen model, evidence, baseline comparison, caveats.

## Validation checks

- `summary_matches_folds` is `true` (reported means and stds recompute from fold scores).
- `report_names_same_best_model` is `true`.
- Selection is never based on accuracy alone (the baseline scores ~76% accuracy while
  predicting no positives).

## Data leakage precautions

- Model selection, threshold choice and any tuning use **cross-validation results on the
  training split only**.
- The holdout is evaluated **once**, only after the critic approves the workflow, using the
  already-selected model refit on the full training split. Holdout results must never feed
  back into model choice, features, or thresholds. If a holdout result is disappointing,
  report it; do not iterate on it.
- `evaluate_cv_results.py` never reads `holdout.csv`.

## Reuses

`adult_income.models.METRICS`; Phase 2 outputs.
