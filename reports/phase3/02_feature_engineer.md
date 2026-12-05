# Phase 3 — Step 2: Feature Engineer handoff

Agent: Feature Engineer. Input: `reports/phase3/01_data_analyst.md`, `src/adult_income/features.py`,
`data/splits/train.csv` only. The holdout (`data/splits/holdout.csv`) was not opened, parsed or
summarized by this agent. No code, data or earlier report was edited.

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `feature-engineering` | `.claude/skills/feature-engineering/scripts/audit_feature_set.py` | `.venv/Scripts/python.exe .claude/skills/feature-engineering/scripts/audit_feature_set.py` | `reports/phase3/feature_audit.json` (`"skill": "feature-engineering"`) |
| `model-preprocessing` | `.claude/skills/model-preprocessing/scripts/check_preprocessing.py` | `.venv/Scripts/python.exe .claude/skills/model-preprocessing/scripts/check_preprocessing.py` | `reports/phase3/preprocessing_check.json` (`"skill": "model-preprocessing"`) |

Console output:

- Feature audit: `[feature-engineering] wrote reports/phase3/feature_audit.json` /
  `suspicious features: []; top sex proxy: relationship`
- Preprocessing check: `[model-preprocessing] wrote reports/phase3/preprocessing_check.json` /
  `all preprocessing checks passed: True`

Both scripts call `require_unchanged_training_split()` (training-split checksum guard) before
reading `train.csv` via `read_split("train")`.

## Inputs used

| Data Analyst finding (`01_data_analyst.md`) | Decision it drove |
|---|---|
| #2 Missingness informative: `workclass` missing 0.0963 vs present 0.2478; `occupation` missing 0.096 vs present 0.2479 | Keep constant `Missing` imputation for categoricals (D10), not most-frequent. Confirmed per fold by `missing_category_encoded: true`. |
| #2 `native-country` missing 0.2606 vs present 0.2389 (not strongly informative) | No separate treatment; the shared `Missing` category is harmless and keeps one consistent categorical step. |
| #3 `zero_share` `capital-gain` 0.917, `capital-loss` 0.9543; 190 top-coded at 99999 | Keep raw values and all rows (no outlier removal). `log1p` / has-gain indicators are only a **proposal** (see Recommendations). |
| #4 Spearman with target: `education-num` 0.3281, `capital-gain` 0.2798, `age` 0.27, `hours-per-week` 0.2697, `capital-loss` 0.1441, `fnlwgt` -0.0087; max pairwise numeric \|ρ\| 0.164 | Keep all five numeric features; no collinearity-driven removal; `fnlwgt` stays excluded (D2). |
| #5 `education_maps_one_to_one`: `true` | Drop `education`, keep `education-num`. Independently re-confirmed: `education_redundant_with_education_num: true`. |
| #6 Rare categories: `Never-worked` n=7, `Holand-Netherlands` n=1 | Keep `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` learned per fold (D10). |
| #7 Strong categorical predictors (`relationship`, `marital-status`, `occupation`, `workclass`) | Keep all five categoricals one-hot encoded. Confirmed by single-feature CV ROC-AUC below. |
| #8 `positive_rate_by_sex` `Female` 0.1103, `Male` 0.3031; `relationship` noted as sex proxy | `sex`, `race` stay excluded (D3); proxy strength measured below and passed to fairness analysis. |
| #1 Class imbalance, `positive_rate` 0.2393 | Not a feature/preprocessing change here; passed to Modeling Agent (`class_weight="balanced"` is a modeling choice, resampling only inside the Pipeline). |
| Issues: duplicate groups (43 groups, 88 rows) may cross CV folds | Addressed under Recommendations / issues (CV concern, not a preprocessing concern). |

## Feature decisions

**Final model features (10), unchanged from Phase 2** (`features.py`):

- Numeric (5): `age`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`
- Categorical (5): `workclass`, `marital-status`, `occupation`, `relationship`, `native-country`

**Structure checks** (`feature_audit.json` → `structure_checks`), all pass:
`all_features_present_in_data: true`, `features_and_exclusions_disjoint: true`,
`every_column_accounted_for: true`, `unaccounted_columns: []`,
`education_redundant_with_education_num: true`.

**Exclusions** (every non-feature column is accounted for):

| Column | Reason | Decision ID |
|---|---|---|
| `income` | Target | CLAUDE.md rule 9 (no target leakage) |
| `fnlwgt` | Census sampling weight, not a person attribute; Spearman with target -0.0087 | D2 |
| `sex` | Sensitive attribute, kept for fairness analysis only | D3 |
| `race` | Sensitive attribute, kept for fairness analysis only | D3 |
| `row_id` | Provenance | D9 |
| `source` | Provenance (official train/test file) | D9 |
| `education` | Redundant with `education-num` (one-to-one mapping, verified on train) | CLAUDE.md rule 9 (no D-number in `docs/plan.md`; see Recommendations) |

`age` remains a model feature and is also used for age-band subgroup analysis (D3).

**New transformations:** none adopted. No target-derived features were created; no statistics
were computed outside the Pipeline and hard-coded.

## Leakage screen and proxy findings

**Single-feature CV ROC-AUC** (`single_feature_cv_roc_auc`; logistic regression on one feature,
preprocessing inside 5-fold `StratifiedKFold`, train split only):

| Feature | ROC-AUC |
|---|---|
| `relationship` | 0.7809 |
| `marital-status` | 0.7717 |
| `occupation` | 0.7318 |
| `education-num` | 0.7165 |
| `age` | 0.6826 |
| `hours-per-week` | 0.673 |
| `capital-gain` | 0.5906 |
| `workclass` | 0.5852 |
| `capital-loss` | 0.5353 |
| `native-country` | 0.529 |

Leakage screen: threshold 0.95, `suspicious_features: []`. The highest single-feature AUC is
`relationship` 0.7809, well below the threshold, so **no feature is flagged for target leakage**.

**Proxy strength for excluded sensitive attributes** (`proxy_cramers_v`):

| Feature | Cramér's V vs `sex` | Cramér's V vs `race` |
|---|---|---|
| `relationship` | **0.6476** | 0.0963 |
| `marital-status` | 0.4592 | 0.0822 |
| `occupation` | 0.4284 | 0.0772 |
| `workclass` | 0.1515 | 0.0586 |
| `native-country` | 0.0595 | **0.4049** |

`relationship` × `sex` for Husband/Wife rows (`relationship_sex_crosstab_husband_wife`):
`Husband|Male` 15807, `Husband|Female` 1, `Wife|Female` 1881, `Wife|Male` 3.

Findings:

- **Strongest sex proxy: `relationship`** (Cramér's V 0.6476). `Husband`/`Wife` almost fully
  determine sex (only 1 + 3 rows disagree). `marital-status` (0.4592) and `occupation` (0.4284)
  are moderate secondary proxies. Excluding `sex` therefore does **not** remove sex information from
  the model; the fairness analysis must report metrics by `sex` and state this proxy explicitly.
- **Strongest race proxy: `native-country`** (Cramér's V 0.4049). Other features are weak race
  proxies (all < 0.1). The fairness analysis should note this when reporting by `race`.
- The 4 Husband/Female + Wife/Male rows look like coding inconsistencies in the source data; they
  are kept (no deletion, consistent with D8's no-deletion stance) and noted only.
- No proxy-removal is recommended for the primary model: `relationship` is also the single most
  predictive feature (0.7809). Any proxy ablation is a fairness-analysis proposal, not a change here.

## Preprocessing decisions for the modeling agent

Use `adult_income.features.build_pipeline(model)` for **every** model (including the
`DummyClassifier`). Do not build preprocessing elsewhere. Exact pipeline (`pipeline_repr`):

```
Pipeline([
  ("preprocess", ColumnTransformer([
      ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale",  StandardScaler())]),
              ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]),
      ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                 min_frequency=10, sparse_output=False))]),
              ["workclass", "marital-status", "occupation", "relationship", "native-country"]),
  ], remainder="drop", verbose_feature_names_out=True)),
  ("model", <estimator>),
])
```

Why each step:

- **Numeric median imputation:** the train split has no numeric missing values (Data Analyst:
  only `workclass`, `occupation`, `native-country` are missing), so this is a defensive no-op that
  protects against missing values at prediction time.
- **`StandardScaler`:** needed for logistic regression (regularized, gradient-based); harmless for
  tree models. Learned per fold.
- **Constant `Missing` category (D10):** missingness of `workclass`/`occupation` is predictive of
  `<=50K` (0.0963 / 0.096 vs 0.2478 / 0.2479), so it must be kept as its own category.
- **Rare grouping `min_frequency=10` + `handle_unknown="infrequent_if_exist"` (D10):** groups
  categories with < 10 rows in the fitting fold and avoids errors on categories unseen in a fold.
- **`remainder="drop"`:** every excluded column (`income`, `fnlwgt`, `sex`, `race`, `row_id`,
  `source`, `education`) is dropped even if passed in. Still pass only `MODEL_FEATURES` via
  `split_features_target()`.

**Structure evidence** (`structure_checks`): `is_column_transformer: true`,
`numeric_columns: true`, `categorical_columns: true`, `remainder_dropped: true`,
`all_models_use_pipeline_with_preprocess_first: true`; steps `num` = `SimpleImputer`,
`StandardScaler`; `cat` = `SimpleImputer`, `OneHotEncoder`.

**Per-fold evidence** (`per_fold`, 5-fold `StratifiedKFold(shuffle=True, random_state=42)` from
`make_cv()`):

| Fold | train_rows | scaler mean = fold mean | scaler mean ≠ full-train mean | infrequent learned | infrequent matches fold counts | val no NaN | output cols | `Missing` encoded | excluded cols no effect |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 31258 | true | true | `workclass`: Never-worked; `native-country`: Holand-Netherlands, Honduras | true | true | 83 | true | true |
| 2 | 31258 | true | true | `workclass`: Never-worked; `occupation`: Armed-Forces; `native-country`: Holand-Netherlands, Honduras | true | true | 83 | true | true |
| 3 | 31258 | true | true | `workclass`: Never-worked; `native-country`: Holand-Netherlands, Scotland | true | true | 83 | true | true |
| 4 | 31259 | true | true | `workclass`: Never-worked; `native-country`: Holand-Netherlands, Honduras, Hungary | true | true | 82 | true | true |
| 5 | 31259 | true | true | `workclass`: Never-worked; `occupation`: Armed-Forces | true | true | 83 | true | true |

`all_checks_passed: true`.

What this proves:

- Scaling is learned from each training fold only (`scaler_mean_equals_fold_train_mean` true and
  `scaler_mean_differs_from_full_train_mean` true in all 5 folds).
- Rare-category grouping is decided per fold: the infrequent sets differ between folds
  (e.g. `Armed-Forces` is rare only in folds 2 and 5; `Scotland` only in fold 3; `Hungary` only in
  fold 4), each matches that fold's own counts, and the output width differs (82 in fold 4 vs 83
  elsewhere).
- Validation output is complete (no NaN) and `Missing` columns exist for `workclass`,
  `occupation`, `native-country` in every fold.
- Setting `sex`, `race`, `source` to `"zzz"` and `fnlwgt`, `row_id` to 0 leaves the transformed
  validation output identical in every fold.

**Instructions to the Modeling Agent:**

1. Pass `build_pipeline(model)` directly to cross-validation / `GridSearchCV`; never call `fit`
   or `fit_transform` on the preprocessor outside the Pipeline, and never on the holdout.
2. Hyperparameter search must tune `model__...` parameters inside CV on the training split only.
   If preprocessing parameters are tuned (e.g. `preprocess__cat__encode__min_frequency`), they too
   stay inside the Pipeline.
3. Class imbalance: `class_weight="balanced"` on the estimator is acceptable; any resampling must
   be a Pipeline step after `preprocess` (requires a new dependency, not recommended).
4. Use the same CV splitter for all models so comparisons are paired (see the duplicate-group
   recommendation below for which splitter).

## Recommendations / issues

Proposals only. No code was changed; the Supervisor decides.

1. **Duplicate records across CV folds (Data Analyst note: 43 groups / 88 rows).**
   - *Is it a preprocessing/feature concern?* **No, practically.** All learned preprocessing
     steps (median imputer, scaler, constant imputer, one-hot encoder) are unsupervised: they do not
     use `y`, so a duplicate's label cannot leak through them. A duplicate in the training fold
     shifts a fold's means/category counts by at most a few rows out of 31258+, which is negligible
     and is not leakage. The duplicates are genuine census records (kept by D8), so no feature is
     derived from them and none should be.
   - *Is it a CV concern?* **Yes.** `make_cv()` is plain `StratifiedKFold`, which can put one copy
     of an identical record in a training fold and another in the validation fold. The estimator
     (especially `RandomForestClassifier`, which can memorize records) then scores a record it has
     effectively seen, with the same label in the 39 non-conflicting groups, giving a small optimistic
     bias in CV metrics, out-of-fold predictions and therefore out-of-fold threshold selection. It is
     inconsistent with D8, which already keeps identical records on one side of the train/holdout
     split. The effect is expected to be small (88 of 39073 rows), but it has not been measured.
   - *Recommendation:* switch the CV splitter to
     `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with
     `groups = adult_income.split.duplicate_group_ids(train_df)` (the same 14-attribute grouping used
     for the holdout split), and pass `groups` through `cross_validate`, hyperparameter search and
     `cross_val_predict` (out-of-fold thresholds). This touches `models.make_cv` /
     `cross_validate_model`, `train.py`, and the two skill scripts that call `make_cv().split(X, y)`,
     so it needs Supervisor approval and a `docs/plan.md` decision entry. If not adopted, the
     Modeling Agent should state in its report that CV uses ungrouped folds and that duplicates
     (88 rows) may slightly inflate CV scores.
2. **Unseen category without an infrequent bucket (fold 5, `native-country`).** In fold 5 no
   infrequent `native-country` category was learned, and `infrequent_matches_fold_counts` is true,
   so `Holand-Netherlands` (1 row in train) must be in fold 5's validation part. With
   `handle_unknown="infrequent_if_exist"` and no infrequent bucket, scikit-learn encodes such a
   value as all zeros for that feature (documented behaviour; inferred here, not directly asserted by
   the script). It does not raise an error, drop a row or produce NaN (`validation_output_has_no_nan`
   true), and it affects one validation row, so no action is required. The final model fit on the
   whole training split will learn `Holand-Netherlands` as infrequent (n=1 < 10). Optional: the
   `model-preprocessing` skill text "unseen categories must map to the infrequent bucket" could be
   refined to "map to the infrequent bucket when one exists, otherwise to all zeros".
3. **Capital features for the linear model (optional ablation).** Given `zero_share` 0.917 /
   0.9543 and the top-coded 99999 values, a stateless `FunctionTransformer(np.log1p)` on
   `capital-gain`/`capital-loss` (inside the Pipeline, before scaling) may help
   `LogisticRegression`. The single-feature AUCs above cannot show this (a monotone transform does
   not change a single-feature AUC), so it should only be adopted if a CV comparison of the full
   pipeline shows a gain, and applied identically to all models.
4. **Record a decision ID for dropping `education`.** It is required by CLAUDE.md rule 9 but has no
   D-number in `docs/plan.md`; proposing one (e.g. D12) would make every exclusion traceable to a
   decision.
5. **Fairness analysis inputs.** Report the `relationship`→`sex` proxy (Cramér's V 0.6476; Husband
   15807/15808 male, Wife 1881/1884 female) and the `native-country`→`race` proxy (0.4049) alongside
   subgroup metrics. A proxy-removal ablation (model without `relationship`) could be considered as a
   fairness experiment, not as a change to the primary model.
6. **Leakage screen uses ungrouped CV.** `audit_feature_set.py` also uses plain `make_cv()`. With
   all AUCs ≤ 0.7809 against a 0.95 threshold, duplicates cannot change the screen's conclusion.
