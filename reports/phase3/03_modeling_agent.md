# Phase 3 — Step 3: Modeling Agent handoff

Agent: Modeling Agent. Input: `reports/phase3/02_feature_engineer.md`, `src/adult_income/features.py`,
`src/adult_income/models.py`, `data/splits/train.csv` only (through the skill scripts). The holdout
(`data/splits/holdout.csv`) was not loaded, predicted on or evaluated by this agent. No code, data,
model logic or hyperparameters were changed. All numbers below are copied from script outputs.

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `model-training` | `.claude/skills/model-training/scripts/reproduce_cv.py` | `.venv/Scripts/python.exe .claude/skills/model-training/scripts/reproduce_cv.py` | `reports/phase3/training_run.json` (`"skill": "model-training"`); regenerated `reports/phase2_model_comparison.{md,csv}`, `reports/phase2_cv_folds.csv`, `configs/phase2_model_configs.json` |
| `model-evaluation` | `.claude/skills/model-evaluation/scripts/evaluate_cv_results.py` | `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py` | `reports/phase3/cv_evaluation.json` (`"skill": "model-evaluation"`) |

Console output:

- Training:
  ```
  DummyClassifier: ROC-AUC 0.5000
  LogisticRegression: ROC-AUC 0.9063
  RandomForestClassifier: ROC-AUC 0.8968
  Wrote reports/phase2_model_comparison.md, .csv, phase2_cv_folds.csv, configs/phase2_model_configs.json
  [model-training] wrote reports/phase3/training_run.json
  identical outputs: True, max diff: 0.0
  ```
- Evaluation:
  ```
  [model-evaluation] wrote reports/phase3/cv_evaluation.json
  selected: LogisticRegression (gap 0.0096, AP agrees: True); overfitting warnings: ['RandomForestClassifier']
  ```

## Preprocessing confirmation

**The code matches the Feature Engineer's decisions.** I compared `02_feature_engineer.md`
("Preprocessing decisions for the modeling agent") line by line with the source:

| Feature Engineer decision | Code (`src/adult_income/`) | Match |
|---|---|---|
| Numeric features: `age`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week` | `features.py` `NUMERIC_FEATURES` | yes |
| Categorical features: `workclass`, `marital-status`, `occupation`, `relationship`, `native-country` | `features.py` `CATEGORICAL_FEATURES` | yes |
| Exclusions `income`, `fnlwgt`, `sex`, `race`, `row_id`, `source`, `education` | `features.py` `EXCLUDED_COLUMNS`; `split_features_target()` selects only `MODEL_FEATURES` | yes |
| Numeric: `SimpleImputer(strategy="median")` then `StandardScaler()` | `build_preprocessor()` `numeric` pipeline | yes |
| Categorical: `SimpleImputer(strategy="constant", fill_value="Missing")` then `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)` | `build_preprocessor()` `categorical` pipeline (`MISSING_CATEGORY="Missing"`, `RARE_CATEGORY_MIN_FREQUENCY=10`) | yes |
| `ColumnTransformer(..., remainder="drop", verbose_feature_names_out=True)` | `build_preprocessor()` return value | yes |
| Every model, including `DummyClassifier`, uses `build_pipeline(model)` | `models.py` `candidate_models()` wraps all three estimators in `build_pipeline(...)` | yes |
| Pipeline passed directly to CV, preprocessing refit per fold | `models.py` `cross_validate_model()` passes the full Pipeline to `sklearn.model_selection.cross_validate` | yes |
| Same splitter for all models (paired comparison) | `make_cv()` = `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, used for every model | yes |
| No class weighting / resampling adopted | `LogisticRegression` and `RandomForestClassifier` have `class_weight=None` (`configs/phase2_model_configs.json`); no resampling step | yes (consistent: FE listed `class_weight="balanced"` only as an acceptable option) |

`configs/phase2_model_configs.json` records features (numeric, categorical, excluded with reasons),
preprocessing steps and `fit_scope` ("inside the Pipeline, refit on each cross-validation training
fold"), all model parameters, CV settings (`StratifiedKFold`, `n_splits` 5, `shuffle` true,
`random_state` 42), decision threshold 0.5, library versions (Python 3.12.10, scikit-learn 1.9.1,
pandas 3.1.2, numpy 2.5.5) and the training-file SHA-256
(`7dbe6a0e0a88016c23e3eab35b085bff664a87f49dcc26e61c355851a46369cf`, 39073 rows).
Minor note: the config's string for the encoder omits `sparse_output=False`; the code sets it. This
is a description gap only, not a behaviour difference.

Randomness: `DummyClassifier`, `LogisticRegression` and `RandomForestClassifier` all have
`random_state=42`; the CV splitter is stratified and seeded with 42.

## Cross-validation results

Source: `reports/phase3/training_run.json` (`cv_mean`, `cv_std`), identical to
`reports/phase2_model_comparison.csv`. 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on
`data/splits/train.csv` (39073 rows). Precision, recall and F1 use the 0.5 threshold. Values are
mean ± std across the 5 validation folds, exactly as written in the JSON.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---|---|---|---|---|---|
| DummyClassifier | 0.76073 ± 4.9e-05 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.5 ± 0.0 | 0.23927 ± 4.9e-05 |
| LogisticRegression | 0.852814 ± 0.002953 | 0.735567 ± 0.008721 | 0.60092 ± 0.004886 | 0.661455 ± 0.006222 | 0.906333 ± 0.001029 | 0.766959 ± 0.002273 |
| RandomForestClassifier | 0.849461 ± 0.003045 | 0.711434 ± 0.009221 | 0.62413 ± 0.010879 | 0.664861 ± 0.007113 | 0.896751 ± 0.001282 | 0.754482 ± 0.007595 |

Per-fold train and validation scores: `reports/phase2_cv_folds.csv` (15 rows: 3 models × 5 folds).

Consistency checks (`cv_evaluation.json` → `consistency_checks`), all `true`:
`all_metrics_present`, `five_folds_per_model`, `summary_matches_folds`,
`report_table_has_mean_and_std`. Also `report_names_same_best_model: true` and `holdout_used: false`.

**Metric gap:** CLAUDE.md rule 7 also requires **balanced accuracy** (and a confusion matrix). Neither
is in `models.SCORING` / `METRICS`, so neither script produces them and I do not report a value
(none was computed). Adding `balanced_accuracy` to `SCORING` is a proposal for the Supervisor; I did
not change code.

## Reproducibility

- `reports/phase3/training_run.json` → `outputs_identical_to_previous`: `true` for all four outputs
  (`reports/phase2_model_comparison.csv`, `reports/phase2_model_comparison.md`,
  `reports/phase2_cv_folds.csv`, `configs/phase2_model_configs.json`).
- `max_abs_metric_difference_vs_previous`: **0.0**.
- The Phase 2 results were regenerated from scratch and are byte-identical to the previous run, so the
  Phase 2 metrics are genuine and reproducible.

## Model selection

**Selected model: `LogisticRegression`** (`cv_evaluation.json` → `selected_model`).

Evidence (selection rule: highest mean CV ROC-AUC, confirmed by average precision):

- ROC-AUC: LogisticRegression 0.906333 vs runner-up RandomForestClassifier 0.896751;
  `roc_auc_gap` 0.009582, which is 7.47 fold-std units (`roc_auc_gap_in_fold_std_units`).
- Average precision: LogisticRegression 0.766959 vs RandomForestClassifier 0.754482;
  `average_precision_agrees: true`, so the choice is not uncertain.
- In every one of the 5 folds LogisticRegression has the higher validation ROC-AUC
  (`phase2_cv_folds.csv`: 0.906494/0.898436, 0.907213/0.896919, 0.905650/0.895498,
  0.907359/0.897439, 0.904949/0.895460).

Baseline comparison (`beats_baseline`): both LogisticRegression and RandomForestClassifier beat the
DummyClassifier on `roc_auc`, `average_precision` and `f1` (all `true`). The baseline scores ROC-AUC
0.5, average precision 0.23927 (the positive rate) and accuracy 0.76073 with precision, recall and F1
all 0.0: it never predicts `>50K`, which is why accuracy is not used for selection.

Caveats:

1. **F1 leader differs.** `f1_leader_at_0_5_threshold` is **RandomForestClassifier** (F1 0.664861 vs
   0.661455 for LogisticRegression; difference smaller than either model's F1 fold std, 0.006222 /
   0.007113). RandomForest also has higher recall (0.62413 vs 0.60092); LogisticRegression has
   higher precision (0.735567 vs 0.711434). These depend on the 0.5 threshold, which has not been
   chosen yet, so they are not used for selection. The threshold must later be chosen from
   out-of-fold training predictions, never the holdout.
2. **Overfitting.** `overfitting_warnings: ["RandomForestClassifier"]`. Train-minus-validation ROC-AUC
   gap: RandomForestClassifier 0.1 (train ROC-AUC per fold about 0.9967–0.9969 vs validation about
   0.8955–0.8984), LogisticRegression 0.0013. The RandomForest uses unlimited depth and
   `min_samples_leaf=1`, so it nearly memorizes the training folds.
3. **Untuned comparison.** All models use default hyperparameters (Phase 2). Tuning inside CV (for
   example limiting RandomForest depth / leaf size) could change the ranking. No tuning was done here.
4. **Known limitation — duplicate records across CV folds (Supervisor's measurement, not mine).**
   CV uses plain `StratifiedKFold`, so identical records can fall on both sides of a fold boundary.
   The Supervisor measured both schemes on the training split (no code changed): under the current
   `StratifiedKFold`, 75 duplicate groups are split across a train/validation boundary (summed over
   5 folds). Mean CV ROC-AUC with `StratifiedKFold` vs `StratifiedGroupKFold(groups=duplicate
   groups)`: LogisticRegression 0.9063 vs 0.9063 (diff +0.0001); RandomForest 0.8968 vs 0.8958
   (diff +0.0009). Average precision diffs: +0.0003 and +0.0014. The ranking is unchanged.
   Supervisor decision: keep the existing `StratifiedKFold` logic for Phase 3, report this as a
   known limitation, and propose grouped CV for the next phase, where out-of-fold predictions will be
   used for threshold selection. I did not run grouped CV myself. The ungrouped CV scores above may
   therefore be very slightly optimistic, most visibly for the RandomForest (which can memorize
   records), consistent with its larger measured diff.
5. **Missing metrics.** Balanced accuracy and the confusion matrix are not yet produced (see above).

Holdout: not touched. The selected model must be refit on the full training split and evaluated on
the holdout once, only after the Critic's pre-holdout audit passes.

## Artifacts for the critic

Code to audit:

- `src/adult_income/features.py` — feature lists, exclusions, `build_preprocessor()`, `build_pipeline()`
- `src/adult_income/models.py` — `candidate_models()`, `make_cv()`, `SCORING`/`METRICS`, `cross_validate_model()`
- `src/adult_income/train.py` — Phase 2 workflow (`verified_training_data()`, report writing)
- `src/adult_income/skill_tools.py` — checksum guard and stamped JSON writer
- `.claude/skills/model-training/scripts/reproduce_cv.py`
- `.claude/skills/model-evaluation/scripts/evaluate_cv_results.py`
- `.claude/skills/model-training/SKILL.md`, `.claude/skills/model-evaluation/SKILL.md`

Configs:

- `configs/phase2_model_configs.json` — features, preprocessing, model params, CV settings, versions, train SHA-256
- `data/checksums.json` — recorded split checksums

Outputs:

- `reports/phase3/training_run.json` — CV mean/std, reproducibility flags
- `reports/phase3/cv_evaluation.json` — consistency checks, baseline comparison, selection, F1 leader, overfitting
- `reports/phase2_cv_folds.csv` — per-fold train/validation scores (source of all means/stds)
- `reports/phase2_model_comparison.csv`, `reports/phase2_model_comparison.md` — comparison table and selection text

Suggested checks for the Critic: recompute means/stds from `phase2_cv_folds.csv`; confirm no code
path in the two skill scripts or `train.py` parses `holdout.csv` (`skill_tools.checksum_status()`
only hashes it); confirm preprocessing is inside the Pipeline passed to `cross_validate`; note the
ungrouped-CV limitation and the missing balanced-accuracy / confusion-matrix metrics.
