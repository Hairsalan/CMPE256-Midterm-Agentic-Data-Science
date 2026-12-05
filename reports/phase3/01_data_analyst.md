# Phase 3 — Step 1: Data Analyst handoff

Agent: Data Analyst. Input: `data/splits/train.csv` only. The holdout (`data/splits/holdout.csv`)
was not opened, parsed or summarized; it was only hashed by the profiling script's checksum check.

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `data-profiling-cleaning` | `.claude/skills/data-profiling-cleaning/scripts/profile_training_split.py` | `.venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/profile_training_split.py` | `reports/phase3/data_profile.json` (`"skill": "data-profiling-cleaning"`) |
| `exploratory-data-analysis` | `.claude/skills/exploratory-data-analysis/scripts/run_training_eda.py` | `.venv/Scripts/python.exe .claude/skills/exploratory-data-analysis/scripts/run_training_eda.py` | `reports/phase3/eda_findings.json` (`"skill": "exploratory-data-analysis"`), regenerated `reports/phase2_eda.md` and `reports/figures/fig1..fig5*.png` |

Console output:

- Profiling: `rows=39,073 missing={'workclass': 2201, 'occupation': 2208, 'native-country': 687} checks_passed=True`
- EDA: `EDA: 5 figures -> reports/figures/, report -> reports/phase2_eda.md` / `identical outputs: True`

## Data profile

Source: `reports/phase3/data_profile.json`.

- **Rows:** 39073; 17 columns (`row_id`, `source`, 14 attributes, `income`).
- **Source counts:** `train` 26091, `test` 12982 (official UCI files, provenance only).
- **Target balance:** `<=50K` 29724, `>50K` 9349; `positive_rate` 0.23927 (matches the expected ~24%).
- **Missing values (`missing_by_column`):** `workclass` 2201, `occupation` 2208, `native-country` 687.
  Only the three expected columns have missing values. `rows_with_any_missing`: 2857.
- **Duplicates (`duplicates_within_train`, kept by design, D8):**
  - `rows_in_duplicate_groups` 88, `duplicate_groups` 43, `largest_group_size` 3,
    `group_size_counts` {"2": 41, "3": 2}
  - `exact_duplicate_extra_copies` 41 (attributes + target identical)
  - `groups_with_conflicting_labels` 4 (identical attributes, different income label)
  - `groups_spanning_official_train_and_test` 24
- **Cleaning checks (`cleaning_checks`), all `true`:** `expected_columns`, `row_id_unique`,
  `labels_are_binary`, `no_question_mark_sentinels`, `no_untrimmed_strings`,
  `no_trailing_period_labels`, `numeric_columns_are_int64`, `target_has_no_missing`.
- **Checksums (`checksums_match`), all `true`:** `data/raw/adult.zip`, `data/raw/adult.data`,
  `data/raw/adult.test`, `data/raw/adult.names`, `data/splits/train.csv`, `data/splits/holdout.csv`.
- **`all_checks_passed`: `true`.**

## EDA findings → implications

Sources: `reports/phase3/eda_findings.json` (`findings`) and `reports/phase2_eda.md`.
Reproducibility: `outputs_identical_to_previous` is `true` for `reports/phase2_eda.md` and all five
figures. `reports/phase2_eda.md` states "The holdout split was **not** read."
All implications below are **recommendations**; the Feature Engineer decides.

1. **Class imbalance.** `positive_rate` 0.2393 (report: `>50K` 9,349 rows, 23.9%; `<=50K` 29,724,
   76.1%; "about 3.2 negatives per positive"; always predicting `<=50K` is 76.1% accurate).
   - *Evaluation:* do not select models by accuracy; select on ROC-AUC / PR-AUC (average precision)
     and report F1, precision, recall, balanced accuracy alongside the `DummyClassifier` baseline.
     Use `StratifiedKFold`. Choose any decision threshold from out-of-fold training predictions.
   - *Preprocessing:* consider `class_weight="balanced"` (or resampling inside the Pipeline only).

2. **Missingness is informative for `workclass` / `occupation`, not for `native-country`.**
   - `missingness_vs_target`: `workclass` missing 0.0963 vs present 0.2478; `occupation` missing
     0.096 vs present 0.2479; `native-country` missing 0.2606 vs present 0.2389.
   - Report: `workclass` and `occupation` are missing together in 2,201 rows; `occupation` is
     missing alone in 7 rows, all with workclass `Never-worked` (7).
   - *Preprocessing:* impute categorical missing values with a constant `Missing` category (not
     most-frequent) inside the Pipeline, so the low-income signal of missingness is preserved.

3. **Skewed, zero-inflated, top-coded capital features.**
   - `zero_share`: `capital-gain` 0.917, `capital-loss` 0.9543; `capital_gain_topcoded_99999`: 190.
   - Report: `capital-gain` max 99,999, `capital-loss` max 4,356; means for `<=50K` vs `>50K`:
     `capital-gain` 147.8 vs 4,018.2, `capital-loss` 51.4 vs 194.6.
   - *Features/preprocessing:* for linear models consider a `log1p` transform and/or binary
     "has capital gain / has capital loss" indicators (stateless, so they can live in a
     `FunctionTransformer` inside the Pipeline); tree models can use raw values. Keep the 190
     top-coded rows (no outlier removal).

4. **Correlation with the target (Spearman, `spearman_with_target`).**
   - `education-num` 0.3281, `capital-gain` 0.2798, `age` 0.27, `hours-per-week` 0.2697,
     `capital-loss` 0.1441, `fnlwgt` -0.0087.
   - Report: strongest pairwise correlation among numeric model features is
     `education-num`–`hours-per-week` (|ρ| = 0.164), "multicollinearity among numeric features is
     not a concern".
   - *Features:* keep all five numeric features; `fnlwgt` carries essentially no signal and stays
     excluded (D2). Standard scaling for linear models, fit inside the Pipeline.

5. **`education` is redundant.** `education_maps_one_to_one`: `true`.
   - *Features:* keep only `education-num` (ordinal, numeric); drop `education` (rule 9).

6. **Rare categories (`categories_below_10_rows`).** `workclass`: `Never-worked`;
   `native-country`: `Holand-Netherlands`; none in `marital-status`, `occupation`,
   `relationship`. Report: `Never-worked` n=7 (0.0% >50K), `Holand-Netherlands` n=1 (0.0% >50K);
   `native-country` has 42 categories and is dominated by `United-States` (89.7%).
   - *Preprocessing:* `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` (or
     equivalent) learned on training folds only; categories rare in one fold may be unseen in
     another, so unknown handling is required.

7. **Strong categorical predictors.** Report: `relationship` `Husband` 44.9%, `Wife` 47.2%,
   `Own-child` 1.5% >50K; `marital-status` `Married-civ-spouse` 44.7% vs `Never-married` 4.5%;
   `occupation` `Exec-managerial` 47.5% vs `Priv-house-serv` 1.6%; `workclass` `Self-emp-inc` 55.5%.
   - *Features:* keep `workclass`, `marital-status`, `occupation`, `relationship`,
     `native-country` as one-hot categorical features.

8. **Fairness context (not model features).** `positive_rate_by_sex`: `Female` 0.1103, `Male`
   0.3031. Report: race positive rates range from `Asian-Pac-Islander` 26.0% (n=1,215) to `Other`
   11.7% (n=334).
   - *Features:* `sex` and `race` stay excluded (D3), but the report notes `relationship`
     (`Husband`/`Wife`) is a strong proxy for sex.
   - *Evaluation:* the fairness/subgroup analysis should report metrics by `sex`, `race` and age
     band, and should acknowledge the `relationship` proxy.

9. **Recommended model feature set** (as listed in `reports/phase2_eda.md` §6): `age`,
   `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`, `workclass`,
   `marital-status`, `occupation`, `relationship`, `native-country`. Excluded: `income`,
   `fnlwgt`, `sex`, `race`, `row_id`, `source`, `education`.

## Issues found

No blocking issues. All cleaning checks and checksums pass, and the EDA outputs are byte-identical
to the previous run. Notes for downstream agents (not failures):

- **Label noise from duplicates:** `groups_with_conflicting_labels` is 4, meaning identical
  attribute records with different labels. They are kept by design (D8) and grouped, so this is
  irreducible noise, not something to correct.
- **Grouped CV recommended:** duplicate groups exist inside the training split (43 groups, 88 rows).
  Plain `StratifiedKFold` could put identical records in both a training fold and a validation
  fold, which would slightly inflate CV scores. Consider `StratifiedGroupKFold` with the same
  duplicate-group ids used for the holdout split. The effect is likely small (88 of 39073 rows).
- **Provenance text:** `reports/phase2_eda.md` still says it was generated by
  `python scripts/run_phase2.py`, even though this run regenerated it through the skill script.
  The content is identical, so this is cosmetic only.
