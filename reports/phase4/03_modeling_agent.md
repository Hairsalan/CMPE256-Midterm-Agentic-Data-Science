# Phase 4: Step 3, Modeling Agent handoff (Task A, training side)

Input used: `data/splits/train.csv` only (39073 rows, SHA-256 `7dbe6a0e0a88016c23e3eab35b085bff664a87f49dcc26e61c355851a46369cf`,
verified by `require_unchanged_training_split()` in both skill scripts), plus the Feature Engineer handoff
`reports/phase4/02_feature_engineer.md`. I did not open, read or score `data/splits/holdout.csv`, and I did **not**
run `evaluate_holdout.py` (Task B is not authorized). I did not edit any code, hyperparameter or threshold.
Every number below is copied from a generated artifact, which is named next to it.

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `model-training` | `run_grouped_cv.py` (run 1) | `.venv/Scripts/python.exe .claude/skills/model-training/scripts/run_grouped_cv.py` | `reports/phase4/grouped_cv_run.json`, `reports/phase4_model_comparison.csv`, `reports/phase4_cv_folds.csv`, `reports/phase4_cv_fold_distribution.csv` |
| `model-training` | `run_grouped_cv.py` (run 2, reproducibility check) | `.venv/Scripts/python.exe .claude/skills/model-training/scripts/run_grouped_cv.py` | same files; `outputs_identical_to_previous_run` all `true` |
| `model-evaluation` (steps 1-5) | `evaluate_cv_results.py` | `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py` | `reports/phase4/model_selection.json`, `reports/phase4_model_comparison.md`, `reports/phase4_oof_predictions.csv`, `reports/phase4_threshold_curve.csv`, `configs/phase4_final_model.json` |

Console output: run 1 and run 2 both printed `DummyClassifier: grouped CV ROC-AUC 0.5000`,
`LogisticRegression: grouped CV ROC-AUC 0.9063`, `RandomForestClassifier: grouped CV ROC-AUC 0.8958`,
`grouped CV checks passed: True`. The evaluation script printed
`Selected LogisticRegression; threshold 0.35 (OOF F1 0.6911)` and
`selected LogisticRegression, threshold 0.35; checks passed: True`.

Read-only inspection (no files written): a short `pandas` read of `reports/phase4_cv_folds.csv` (per-fold
ROC-AUC/AP) and `reports/phase4_threshold_curve.csv` (F1 for thresholds 0.30-0.40), used in the sections below.

## Preprocessing confirmation

The code matches the Feature Engineer's "Preprocessing decisions for the modeling agent", with D19 applied as the supervisor decided.

- `src/adult_income/features.py`: `MODEL_FEATURES` = 5 numeric (`age`, `education-num`, `capital-gain`,
  `capital-loss`, `hours-per-week`) + 5 categorical (`workclass`, `marital-status`, `occupation`,
  `relationship`, `native-country`). `EXCLUDED_COLUMNS` = `income`, `fnlwgt`, `sex`, `race`, `row_id`,
  `source`, `education`. `build_preprocessor()` = numeric `SimpleImputer(median)` -> `StandardScaler()`;
  categorical `SimpleImputer(constant, "Missing")` -> `OneHotEncoder(handle_unknown="infrequent_if_exist",
  min_frequency=10, sparse_output=False)`; `remainder="drop"`. This is identical to the `pipeline_repr` quoted in the handoff.
- No `log1p` on the capital features. This matches supervisor decision R1 = not adopted (`docs/plan.md` D19b,
  known limitation). The `education` exclusion is recorded as D19a.
- `src/adult_income/models.py`: `candidate_models()` wraps all three estimators, **including the
  `DummyClassifier`**, in `build_pipeline()`. `make_grouped_cv()` = `StratifiedGroupKFold(5, shuffle=True,
  random_state=42)`. `cross_validate_model()` raises `ValueError` if a grouped splitter gets no groups (D15).
  Hyperparameters: `DummyClassifier(strategy="most_frequent", random_state=42)`, `LogisticRegression(max_iter=1000,
  random_state=42)`, `RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=42)`.
- `src/adult_income/final.py`: `training_data()` builds `X` with `split_features_target()` (`df[MODEL_FEATURES]`) and
  keeps `groups = duplicate_group_ids(df)` as a separate Series. The groups are passed only as `groups=` to
  `cross_validate_model` and `cross_val_predict`. The script confirms `model_input_columns_are_exactly_model_features: true`.
  The threshold is selected from the saved OOF file (`pd.read_csv(OOF_CSV)`). The holdout is never read in this module.

## Grouped CV integrity

Source: `reports/phase4/grouped_cv_run.json` (`"skill": "model-training"`). `all_checks_passed`: **true**.

| Check | Value |
|---|---|
| `no_group_crosses_folds` | true (`groups_crossing_folds_total` 0) |
| `every_group_in_exactly_one_validation_fold` | true |
| `group_ids_not_in_model_features` | true |
| `fold_positive_rates_within_1pp` | true |
| `outputs_identical_to_previous_run` (run 2) | `phase4_model_comparison.csv` true, `phase4_cv_folds.csv` true, `phase4_cv_fold_distribution.csv` true |

In run 1 the previous-run comparison was not available because no Phase 4 CSVs existed yet. Run 2 is the reproducibility evidence.

Groups: `rows` 39073, `n_groups` 39028, `duplicate_groups` 43, `rows_in_duplicate_groups` 88,
`conflicting_label_groups` 4.

Class distribution per fold (`fold_distribution`):

| Fold | Train rows | Val rows | Val positives | Val negatives | Val positive rate | Train positive rate | Val rows in duplicate groups | Groups crossing |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31258 | 7815 | 1870 | 5945 | 0.23928342930262317 | 0.23926674771258558 | 19 | 0 |
| 2 | 31258 | 7815 | 1870 | 5945 | 0.23928342930262317 | 0.23926674771258558 | 17 | 0 |
| 3 | 31258 | 7815 | 1870 | 5945 | 0.23928342930262317 | 0.23926674771258558 | 18 | 0 |
| 4 | 31258 | 7815 | 1870 | 5945 | 0.23928342930262317 | 0.23926674771258558 | 18 | 0 |
| 5 | 31260 | 7813 | 1869 | 5944 | 0.23921669013183156 | 0.23928342930262317 | 16 | 0 |

## Cross-validation results

Source: `reports/phase4_model_comparison.csv`. Values are mean ± std (ddof=1) over the 5 grouped validation folds.
Threshold metrics use 0.5.

| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | Avg. precision | Train ROC-AUC (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.760730 ± 0.000030 | 0.500000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.500000 ± 0.000000 | 0.239270 ± 0.000030 | 0.500000 |
| LogisticRegression | 0.852584 ± 0.004547 | 0.765890 ± 0.007329 | 0.735503 ± 0.012645 | 0.599638 ± 0.014255 | 0.660580 ± 0.011349 | 0.906266 ± 0.004414 | 0.766671 ± 0.010240 | 0.907655 |
| RandomForestClassifier | 0.850562 ± 0.004723 | 0.774422 ± 0.007884 | 0.712937 ± 0.009616 | 0.628410 ± 0.014190 | 0.667989 ± 0.011906 | 0.895805 ± 0.004837 | 0.753054 ± 0.013221 | 0.996794 |

`model_selection.json` → `consistency_checks.summary_matches_folds` true: the means and stds recompute from `phase4_cv_folds.csv`.

Per-fold validation ROC-AUC / average precision (`reports/phase4_cv_folds.csv`):

| Fold | LR ROC-AUC | RF ROC-AUC | LR AP | RF AP |
|---:|---:|---:|---:|---:|
| 1 | 0.906078 | 0.898599 | 0.768983 | 0.762041 |
| 2 | 0.911902 | 0.901509 | 0.775086 | 0.766344 |
| 3 | 0.908179 | 0.894040 | 0.775590 | 0.743858 |
| 4 | 0.899812 | 0.888734 | 0.750901 | 0.734858 |
| 5 | 0.905361 | 0.896145 | 0.762794 | 0.758169 |

## Model selection

Source: `reports/phase4/model_selection.json` (`"skill": "model-evaluation"`, `holdout_used: false`).
`all_checks_passed`: **true**. All 9 consistency checks are true: `all_seven_metrics_present`,
`five_folds_per_model`, `summary_matches_folds`, `baseline_included`, `oof_rows_equal_training_rows`,
`oof_folds_are_1_to_5`, `threshold_rederived_from_saved_oof`, `config_names_selected_model`, `report_names_selected_model`.

- **Selected model: `LogisticRegression`**. Runner-up: `RandomForestClassifier`.
- Evidence (rule: highest mean grouped-CV ROC-AUC, confirmed by AP, must beat the Dummy):
  - ROC-AUC 0.906266 vs 0.895805. `roc_auc_difference` 0.010461000000000054, `roc_auc_difference_in_fold_std`
    2.1627041554682767 (the gap is about 2.2 times the larger fold std).
  - `average_precision_agrees`: true (0.766671 vs 0.753054).
  - In the per-fold table above, LR has the higher ROC-AUC and the higher AP in all 5 folds.
- Baseline comparison: `beats_baseline_on_roc_auc_and_average_precision` true.
  - `DummyClassifier`: ROC-AUC 0.500000, AP 0.239270, balanced accuracy 0.500000, F1 0.000000, and accuracy
    0.760730. That accuracy comes from predicting no positives at all, so accuracy alone is not a valid criterion.
  - `beats_baseline` is true for both trained models on `roc_auc`, `average_precision`, `balanced_accuracy` and `f1`.
- Caveats:
  - **Metric leaders differ** (`leader_per_metric`):
    - LR leads on accuracy, precision, roc_auc and average_precision.
    - **RandomForestClassifier leads at the default 0.5 threshold on balanced_accuracy (0.774422 vs 0.765890),
      recall (0.628410 vs 0.599638) and F1 (0.667989 vs 0.660580).**
    - These are threshold-dependent metrics, measured at 0.5 for both models. Ranking metrics are the selection
      criterion. After threshold selection, LR's pooled OOF F1 at 0.35 is 0.6910581296546209. RF was not
      threshold-tuned, so this is not a like-for-like comparison.
  - **Overfitting** (`overfitting_gap_train_minus_val_roc_auc`):
    - LR 0.0014.
    - RandomForestClassifier 0.101. `overfitting_warnings`: `["RandomForestClassifier"]`. RF train ROC-AUC is 0.996794 vs
      validation 0.895805: the trees, with default depth, nearly memorize the training folds.
    - This did not affect the selected model. RF hyperparameters were not tuned, by design.
  - Effect of grouping vs the ungrouped Phase 2 CV (`phase4_model_comparison.md`): LR ROC-AUC 0.906333 → 0.906266,
    RF 0.896751 → 0.895805. These are negligible changes, as expected with only 43 duplicate groups.
  - The selection depends on the D19b limitation. Without `log1p`, LR may handle the zero-inflated capital features
    suboptimally. LR still wins under the current pipeline.
  - Informational: `configs/phase4_final_model.json` → `params` records `"penalty": "deprecated"` and `"l1_ratio": 0.0`.
    scikit-learn 1.9.1 reports `penalty` this way. With `l1_ratio` 0.0 the penalty is the default L2
    (C=1.0, lbfgs). The default estimator is unchanged.

## Threshold

Source: `model_selection.json`, `reports/phase4_model_comparison.md`, `configs/phase4_final_model.json`,
`reports/phase4_threshold_curve.csv`.

- Rule: maximize F1 on pooled grouped out-of-fold training predictions of the selected model over thresholds
  0.01, 0.02, ..., 0.99; ties go to the threshold closest to 0.5. Source: `reports/phase4_oof_predictions.csv`,
  which has 39073 rows (one per training row) and folds 1-5.
- **Selected threshold: 0.35** (`decision_threshold` in `configs/phase4_final_model.json`), `n_tied` 1.
  `threshold_rederived_from_saved_oof`: true.
- Pooled OOF F1 at 0.35: **0.6910581296546209**. At 0.5: **0.6606174876266793**.
- Per-fold F1 at 0.35: 0.697202, 0.693949, 0.692634, 0.674577, 0.696691 (report: 0.6910 ± 0.0094).
  Per-fold F1 at 0.5: 0.661436, 0.663127, 0.660688, 0.642984, 0.674664 (report: 0.6606 ± 0.0113).
  F1 at 0.35 is higher in **5 of 5** folds.
- Pooled OOF metrics at 0.35 vs at 0.5:

| Metric | At 0.35 | At 0.5 |
|---|---:|---:|
| Accuracy | 0.8418089217618304 | 0.8525836255214598 |
| Balanced accuracy | 0.8067224544894571 | 0.7658893506356819 |
| Precision | 0.6486207543629199 | 0.7354060081332808 |
| Recall | 0.7394373729810675 | 0.599636324740614 |
| F1 | 0.6910581296546209 | 0.6606174876266793 |
| ROC-AUC (pooled) | 0.9062147454517167 | 0.9062147454517167 |
| Average precision (pooled) | 0.7664199654822192 | 0.7664199654822192 |

- OOF confusion matrix at 0.35: TN 25979, FP 3745, FN 2436, TP 6913. At 0.5: TN 27707, FP 2017, FN 3743, TP 5606.
- The F1 curve is flat near the optimum (`phase4_threshold_curve.csv`):
  - 0.30 0.689393, 0.31 0.689796, 0.32 0.689353, 0.33 0.689840, 0.34 0.690289, **0.35 0.691058**,
    0.36 0.689059, 0.37 0.690053, 0.38 0.689872, 0.39 0.689092, 0.40 0.686793.
  - Any threshold from 0.30 to 0.39 is within 0.0021 F1 of the maximum. The exact value 0.35 is therefore not
    sharply determined, but the gain over 0.5 is consistent across folds.
  - The pooled OOF F1 at the selected threshold is chosen in-sample on the OOF predictions, so it is slightly
    optimistic. The holdout gives the unbiased estimate.
- Trade-off: at 0.35, recall rises by about 0.14 and precision falls by about 0.09 compared with 0.5. Accuracy
  drops from 0.8526 to 0.8418. This is the expected cost of optimizing F1 for the minority class (about 24%).

## Artifacts for the critic

- Code: `src/adult_income/features.py`, `src/adult_income/models.py`, `src/adult_income/final.py`,
  `src/adult_income/evaluation.py` (`select_f1_threshold`, `classification_metrics`, `THRESHOLD_GRID`),
  `src/adult_income/split.py` (`duplicate_group_ids`).
- Skill scripts: `.claude/skills/model-training/scripts/run_grouped_cv.py`,
  `.claude/skills/model-evaluation/scripts/evaluate_cv_results.py`.
- Run records: `reports/phase4/grouped_cv_run.json`, `reports/phase4/model_selection.json`.
- CV evidence: `reports/phase4_model_comparison.csv`, `reports/phase4_cv_folds.csv` (per-fold train and test scores, all 7 metrics),
  `reports/phase4_cv_fold_distribution.csv`.
- Threshold evidence: `reports/phase4_oof_predictions.csv` (SHA-256 `40dc7a0c37cec60de8bfb344faf3d9cf63fd7c53bdd3245db1ca2045caa1a3a4`),
  `reports/phase4_threshold_curve.csv`.
- Frozen choice: `configs/phase4_final_model.json` (`selected_model` LogisticRegression, `decision_threshold` 0.35;
  `evidence_sha256` for `phase4_model_comparison.csv` = `29204d72a6edeeede5867793a49b5c526e52434a4ef3a574c5931226b2bc780a`).
- Human-readable report: `reports/phase4_model_comparison.md`.
- Suggested critic checks:
  1. Re-run `run_grouped_cv.py` and confirm `outputs_identical_to_previous_run` is all true.
  2. Confirm the two `evidence_sha256` values match the current files.
  3. Re-derive the threshold from `phase4_oof_predictions.csv`.
  4. Confirm no Phase 4 training-side code path reads `holdout.csv`. `holdout_used: false` is recorded, and
     `reports/phase4/holdout_access_log.json` does not exist yet.
