---
name: model-evaluation
description: Evaluate Adult Income grouped cross-validation results on seven metrics (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision), compare against the DummyClassifier baseline, select the model by ROC-AUC confirmed by average precision, choose the decision threshold by F1 on grouped out-of-fold training predictions, and run the one-time gated holdout evaluation (confusion matrix, bootstrap CIs, sex/race/age-band subgroups). Use after model training.
---

# Model Evaluation, Threshold Selection and the One-Time Holdout Evaluation

## Purpose

Turn grouped cross-validation results into a defensible, frozen model and threshold using
training data only. Then evaluate that frozen choice on the holdout exactly once, with every
reported number computed from saved predictions.

## When to use

- After `model-training` has produced `reports/phase4_cv_folds.csv`: steps 1–5.
- Only after the critic's pre-holdout review returns `VERDICT: GO` and the supervisor authorizes
  it: steps 6–7.

## Required inputs

- `reports/phase4_cv_folds.csv`, `reports/phase4_model_comparison.csv`
- For the holdout step: `configs/phase4_final_model.json` and `reports/phase4/04_critic_pre_holdout.md`

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py`
2. In `reports/phase4/model_selection.json` confirm `all_checks_passed` is `true`. It covers:
   seven metrics present, five folds, means/stds recompute from folds, baseline included, OOF
   predictions cover the training rows, and the threshold re-derives from the saved OOF file.
3. Selection rule: highest mean grouped-CV **ROC-AUC**, confirmed by **average precision**, and it
   must beat the DummyClassifier. Report `selected_model`, `runner_up`, the gap in fold-std units,
   and `leader_per_metric`. Say so if another model leads on threshold metrics at 0.5.
4. Threshold rule: maximize F1 on pooled grouped OOF predictions of the selected model over
   0.01–0.99 (step 0.01); ties go to the value closest to 0.5. Report the threshold, the OOF F1 at
   it and at 0.5, and the per-fold F1. The result is frozen in `configs/phase4_final_model.json`.
5. Report `overfitting_warnings` (train-minus-validation ROC-AUC gaps above 0.05).
6. **Gated. Run once, only with a GO verdict:**
   `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_holdout.py`
   It refuses to run if the holdout was already accessed or the verdict is not GO. It fits the frozen
   model on the full training split, reads the holdout once, and logs the recorded vs observed
   SHA-256 in `reports/phase4/holdout_access_log.json`. It saves the predictions, then computes all
   results from that saved file.
7. Report from `reports/phase4_holdout_evaluation.md`, `reports/phase4_holdout_metrics.json` and
   `reports/phase4_holdout_subgroups.csv`: all seven metrics with 95% bootstrap CIs, the confusion
   matrix, and sex/race/age-band results at the same threshold.

## Expected outputs

- `reports/phase4/model_selection.json` and `reports/phase4/holdout_evaluation.json` (stamped `"skill": "model-evaluation"`)
- `configs/phase4_final_model.json`, `reports/phase4_model_comparison.md`, `reports/phase4_oof_predictions.csv`
- After the gated step: holdout predictions, metrics, subgroups, report and the access log.

## Validation checks

- Selection is never based on accuracy alone (the baseline scores ~76% accuracy with no positives).
- The threshold re-derives from the saved OOF predictions. The holdout metrics recompute from the
  saved holdout predictions. The access log has exactly one entry with matching checksums.

## Data leakage precautions

- Model selection and the threshold use grouped CV results on the training split only.
- The holdout is evaluated **once**, after the critic's GO, with the frozen model and threshold.
  Holdout results never feed back into the model, features or threshold. If a result is
  disappointing, report it; do not iterate.
- Never re-run `evaluate_holdout.py`. It refuses a second access, so recompute reports with
  `adult_income.holdout.report_from_saved_predictions()`, which reads only the saved predictions.

## Reuses

`adult_income.final.select_and_freeze`, `adult_income.evaluation`, `adult_income.holdout`.
