# Phase 4: Step 2, Feature Engineer handoff

Input used: `data/splits/train.csv` only, plus the Data Analyst handoff `reports/phase4/01_data_analyst.md`.
I did not open, parse or summarize `data/splits/holdout.csv`. Both skill scripts call
`require_unchanged_training_split()` and load data through `read_split("train")`.
No code, data or earlier report was edited.

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `feature-engineering` | `audit_feature_set.py` | `.venv/Scripts/python.exe .claude/skills/feature-engineering/scripts/audit_feature_set.py` | `reports/phase4/feature_audit.json` |
| `model-preprocessing` | `check_preprocessing.py` | `.venv/Scripts/python.exe .claude/skills/model-preprocessing/scripts/check_preprocessing.py` | `reports/phase4/preprocessing_check.json` |

Console output: `suspicious features: []; top sex proxy: relationship` and
`all preprocessing checks passed: True`.

Supporting read-only check (training split only, no files written). This inline Python snippet,
run with `PYTHONPATH=src`, confirmed how the groups are built:
`n_attribute_columns 14`, `target_in_attributes False provenance_in_attributes False`,
`X_columns_equal_MODEL_FEATURES True n_groups 39028 rows 39073`, `duplicate_groups_crossing_folds 0`
(summed over the 5 `make_grouped_cv()` folds).

## Inputs used (Data Analyst finding → decision)

| Data Analyst finding (`01_data_analyst.md`) | Decision here |
|---|---|
| #2 Missingness is informative: `workclass` 0.0963 vs 0.2478, `occupation` 0.096 vs 0.2479 | Keep the constant `Missing` category imputation (D10). `missing_category_encoded` is true in all 5 folds |
| #3 Zero-inflated / top-coded capital features (`zero_share` 0.917 / 0.9543; 190 rows at 99999) | Keep both features, scaled inside the Pipeline, and keep the 99999 rows. `log1p` / indicator **not implemented**: see Recommendations R1 |
| #4 Spearman: `fnlwgt` -0.0087; numeric model features max pairwise abs(rho) 0.164 | Exclude `fnlwgt` (D2). Keep all 5 numeric features; collinearity is not a concern |
| #5 `education_maps_one_to_one: true` | Drop `education`, keep `education-num` (CLAUDE.md rule 9). Confirmed again: `education_redundant_with_education_num: true` |
| #6 Rare categories (`Never-worked` n=7, `Holand-Netherlands` n=1) and a note that category lists must not be fixed from EDA counts | Keep `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")` fitted per fold. The per-fold evidence below shows the infrequent sets differ by fold |
| #7 Strong categorical predictors (`relationship`, `marital-status`, `occupation`) | Keep all 5 categorical features |
| #8 Fairness: `sex` / `race` excluded, `relationship` is a likely sex proxy | Exclude `sex` and `race` (D3). The proxy was measured: Cramér's V 0.6476 (see below) |
| Duplicates: 43 groups, 88 rows, 4 conflicting-label groups (D8) | Group ids are used only as `groups=` for `StratifiedGroupKFold` (D15) and are never features |

## Feature decisions

**Final model features (10), unchanged from `src/adult_income/features.py`:**

- Numeric (5): `age`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`
- Categorical (5): `workclass`, `marital-status`, `occupation`, `relationship`, `native-country`

**Exclusions (7)** (`EXCLUDED_COLUMNS`; `feature_audit.json` → `excluded_columns`):

| Column | Reason | Decision ID |
|---|---|---|
| `income` | target | CLAUDE.md rule 9 (no target leakage) |
| `fnlwgt` | census sampling weight; Spearman -0.0087 with target | D2 |
| `sex` | kept for fairness analysis only | D3 |
| `race` | kept for fairness analysis only | D3 |
| `row_id` | provenance | D9 |
| `source` | provenance (official train/test file) | D9 |
| `education` | redundant with `education-num` (one-to-one mapping) | CLAUDE.md rule 9; plan §5 step 6 (no D-number, see R3) |

`age` is a model feature and also a fairness column (`FAIRNESS_COLUMNS = ["sex", "race", "age"]`), as D3 says.

**Structure checks** (`structure_checks`): `all_features_present_in_data` true,
`features_and_exclusions_disjoint` true, `every_column_accounted_for` true,
`unaccounted_columns` `[]`, `education_redundant_with_education_num` true.

**Duplicate group ids are not features (D8, D15).** I confirmed this in code and with the check above:
- `split.duplicate_group_ids` runs `df.groupby(ATTRIBUTE_COLUMNS, dropna=False, sort=True).ngroup()`.
  `ATTRIBUTE_COLUMNS` = `data.COLUMNS` minus `income`. That is the 14 original attributes,
  including `fnlwgt`, `education`, `sex` and `race`. The target is not in it, and the provenance
  columns `row_id`/`source` are not in `COLUMNS`. Missing values count as equal (`dropna=False`),
  so identical records with conflicting labels share one group.
- The group id is a separate Series that is never added to the DataFrame. `split_features_target` returns
  `df[MODEL_FEATURES]` (verified `X_columns_equal_MODEL_FEATURES True`). Both skill scripts pass the
  group ids only as `groups=` to `make_grouped_cv()` (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`).
- On the training split, 39073 rows form 39028 groups, and 0 groups cross a train/validation fold boundary.
  Building the groups learns nothing: it is a deterministic equality grouping.

## Leakage screen and proxy findings

**Single-feature grouped CV ROC-AUC** (`single_feature_cv_roc_auc`). Each value comes from a
LogisticRegression on one feature, with that feature's preprocessing inside the CV pipeline and
`StratifiedGroupKFold` with duplicate groups:

| Feature | ROC-AUC | Feature | ROC-AUC |
|---|---|---|---|
| `relationship` | 0.7809 | `hours-per-week` | 0.673 |
| `marital-status` | 0.7717 | `capital-gain` | 0.5906 |
| `occupation` | 0.732 | `workclass` | 0.5851 |
| `education-num` | 0.7164 | `capital-loss` | 0.5353 |
| `age` | 0.6827 | `native-country` | 0.5297 |

`leakage_screen`: `threshold` 0.95, `suspicious_features` `[]`. The highest value is 0.7809
(`relationship`), well below the threshold. No feature is derived from the target, and no target
encoding is used. **Result: no target-leakage suspects.**

**Proxy findings** (`proxy_cramers_v`, Cramér's V against categorical model features):

| Feature | vs `sex` | vs `race` |
|---|---|---|
| `relationship` | **0.6476** | 0.0963 |
| `marital-status` | 0.4592 | 0.0822 |
| `occupation` | 0.4284 | 0.0772 |
| `workclass` | 0.1515 | 0.0586 |
| `native-country` | 0.0595 | **0.4049** |

- **Strongest proxy for `sex`: `relationship` (0.6476).** The `Husband`/`Wife` × `sex` crosstab
  shows `Husband|Male` 15807, `Husband|Female` 1, `Wife|Female` 1881, `Wife|Male` 3. In effect,
  `relationship` = `Husband`/`Wife` reveals sex. `marital-status` (0.4592) and `occupation` (0.4284)
  are moderate proxies.
- **Strongest proxy for `race`: `native-country` (0.4049).** All other features are ≤ 0.0963.
- Implication: excluding `sex` and `race` (D3) does **not** remove their information from the model.
  The post-holdout fairness analysis (D17 subgroups by sex/race/age band) must examine these
  proxies, mainly `relationship` for sex and `native-country` for race. This is a finding to
  report, not a reason to change features now.

## Preprocessing decisions for the modeling agent

Use `adult_income.features.build_pipeline(model)` for **every** model, including the
`DummyClassifier` baseline. Do not preprocess anything outside it. Exact pipeline
(`preprocessing_check.json` → `pipeline_repr`):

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
- **Numeric median imputation.** No numeric column has missing values in train (data profile), so this is a safety step only.
- **`StandardScaler`.** Needed for LogisticRegression. It has no effect on tree models.
- **Constant `Missing` category.** Missingness predicts the target (D10, analyst finding #2), so it is kept as a category instead of being imputed with the most frequent value.
- **`min_frequency=10` rare grouping and `handle_unknown="infrequent_if_exist"`.** Rare categories are learned on each training fold. Categories never seen in a fold go to the infrequent bucket instead of raising an error.
- **`remainder="drop"`.** Every excluded column is removed, even if it is passed in.

How to fit and evaluate:
- Pass `X = df[MODEL_FEATURES]` (from `split_features_target`) and `groups=duplicate_group_ids(df)` (from `adult_income.split`) to `cross_validate_model(..., cv=make_grouped_cv(), groups=groups)`. The groups are never columns of X. A grouped splitter without groups raises an error (D15).
- The final refit happens once, on the full training split, inside the same Pipeline (D17).

**Structure evidence** (`structure_checks`): `is_column_transformer` true, `numeric_columns` true,
`categorical_columns` true, `remainder_dropped` true,
`all_models_use_pipeline_with_preprocess_first` true, steps `num` = [`SimpleImputer`, `StandardScaler`]
and `cat` = [`SimpleImputer`, `OneHotEncoder`]. `all_checks_passed`: **true**.

**Per-fold evidence** (grouped `StratifiedGroupKFold` folds, `per_fold`):

| Fold | train_rows | scaler mean = fold mean | scaler mean ≠ full-train mean | infrequent categories learned | infrequent matches fold counts | val output no NaN | output cols | `Missing` encoded | excluded cols no effect |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 31258 | true | true | workclass: `Never-worked`; native-country: `Honduras` | true | true | 83 | true | true |
| 2 | 31258 | true | true | workclass: `Never-worked`; native-country: `Holand-Netherlands`, `Honduras` | true | true | 83 | true | true |
| 3 | 31258 | true | true | workclass: `Never-worked`; native-country: `Holand-Netherlands`, `Honduras` | true | true | 83 | true | true |
| 4 | 31258 | true | true | workclass: `Never-worked`; occupation: `Armed-Forces`; native-country: `Holand-Netherlands`, `Honduras` | true | true | 83 | true | true |
| 5 | 31260 | true | true | workclass: `Never-worked`; occupation: `Armed-Forces`; native-country: `Holand-Netherlands`, `Laos` | true | true | 83 | true | true |

How to read this:
- The scaler means match each fold's own training mean and differ from the full-training-split mean. So scaling is learned per fold.
- The infrequent sets differ across folds (`Armed-Forces` only in folds 4–5; `Laos` only in fold 5). In fold 1 the only `Holand-Netherlands` row (n=1) is in validation, so it is unseen at fit time and goes to the infrequent bucket. The validation output still has no NaN, which shows `handle_unknown` works.
- `excluded_columns_have_no_effect`: setting `sex`, `race`, `source` and `education` to `"zzz"` and `fnlwgt` and `row_id` to 0 in validation rows leaves the output identical.

## Recommendations / issues (proposals only; no code was changed)

- **R1 (plan/code mismatch, supervisor decision).** `docs/plan.md` §5 step 6 lists "`log1p` on capital gain/loss" inside the Pipeline, but `build_preprocessor()` does not apply it. The `model-preprocessing` skill also describes the design as "Phase 2, unchanged", without log1p. Options:
  - (a) Record a decision that log1p is not adopted, because the current pipeline has passed all checks.
  - (b) Add a stateless `FunctionTransformer(np.log1p)` to the numeric branch for `capital-gain`/`capital-loss`, and optionally add "has gain/loss" indicators (analyst finding #3). Evaluate this under grouped CV before the pre-holdout gate.

  Either way, record the decision in `docs/plan.md`. This would mostly affect LogisticRegression; tree models are insensitive.
- **R2 (fairness, for the modeling agent and critic).** Report `relationship` (Cramér's V 0.6476 with `sex`; Husband/Wife almost perfectly separates sex) and `native-country` (0.4049 with `race`) as known proxies in the fairness analysis. Excluding `sex`/`race` is not fairness by itself.
- **R3 (documentation).** The `education` exclusion has no D-number in `docs/plan.md`. It is covered by CLAUDE.md rule 9 and plan §5 step 6. Consider adding a decision row so every entry in `EXCLUDED_COLUMNS` points to a decision ID.
- **R4 (minor, informational).** `handle_unknown="infrequent_if_exist"` sends an unseen category to the infrequent bucket only when that column has one. In folds where a column has no infrequent category (for example `occupation`, `relationship` and `marital-status` in folds 1–3), an unseen category would be encoded as all zeros. That is no error and no dropped row, but it is not a separate bucket. The scripts do not report whether any such case occurred; only the fold-1 `Holand-Netherlands` case (with a bucket) is visible in the output. No change is proposed.
- No blocking issues. The feature set and preprocessing are ready for the modeling agent.
