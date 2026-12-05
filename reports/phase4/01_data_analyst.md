# Phase 4 — Step 1: Data Analyst handoff

Input used: `data/splits/train.csv` only. `data/splits/holdout.csv` was not opened, parsed or
summarized by me; it is only hashed by the profiling checksum check (and the acquisition script
reports only the regenerated partition's row count and integrity flags).

## Skills used

| Skill | Script | Exact command (run from project root) | Output |
|---|---|---|---|
| `data-profiling-cleaning` (step 0) | `verify_acquisition.py` | `.venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/verify_acquisition.py` | `reports/phase4/data_acquisition.json` |
| `data-profiling-cleaning` (steps 1–6) | `profile_training_split.py` | `.venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/profile_training_split.py` | `reports/phase4/data_profile.json` |
| `exploratory-data-analysis` | `run_training_eda.py` | `.venv/Scripts/python.exe .claude/skills/exploratory-data-analysis/scripts/run_training_eda.py` | `reports/phase4/eda_findings.json`, regenerated `reports/phase2_eda.md`, `reports/figures/fig1..fig5*.png` |

Console output: `acquisition and preparation checks passed: True`;
`rows=39,073 missing={'workclass': 2201, 'occupation': 2208, 'native-country': 687} checks_passed=True`;
`identical outputs: True`.

## Acquisition and preparation (`data_acquisition.json`)

- Download: `ok: true` from `https://archive.ics.uci.edu/static/public/2/adult.zip`; no `download.error`.
- Fresh download matches recorded checksums: `adult.zip`, `adult.data`, `adult.test`, `adult.names` all `true`.
- Split parameters: `StratifiedGroupKFold, first fold as holdout`, `holdout_fraction` 0.2,
  `random_state` 42, stratified on `income`, grouped on all 14 attributes (duplicate groups).
- Rows: combined 48842, train 39073, holdout partition 9769.
- Integrity: `row_ids_disjoint` true, `row_ids_cover_all_rows` true, `duplicate_groups_crossing_partitions` 0.
- Checks (all `true`): fresh download matches checksums, combined rows match record, regenerated train
  partition identical to saved `train.csv`, train rows match record, row ids disjoint and complete,
  no duplicate group crosses train/holdout.
- `all_checks_passed: true`; `data_written: false` (nothing in `data/` was written).

## Data profile (`data_profile.json`)

- Rows: 39073; 17 columns (`row_id`, `source`, 14 attributes, `income`). Numeric columns are `int64`.
- Source: `train` 26091, `test` 12982 (official UCI files).
- Target: `<=50K` 29724, `>50K` 9349; `positive_rate` 0.23927 (within the expected ~24%).
- Missing values (`missing_by_column`): `workclass` 2201, `occupation` 2208, `native-country` 687;
  `rows_with_any_missing` 2857. Missingness is confined to the three expected columns — no finding.
- Duplicates within train (kept by design, D8; not deleted): `rows_in_duplicate_groups` 88,
  `duplicate_groups` 43 (`group_size_counts`: size 2 → 41, size 3 → 2), `largest_group_size` 3,
  `exact_duplicate_extra_copies` 41, `groups_with_conflicting_labels` 4,
  `groups_spanning_official_train_and_test` 24.
- Cleaning checks (all `true`): `expected_columns`, `row_id_unique`, `labels_are_binary`,
  `no_question_mark_sentinels`, `no_untrimmed_strings`, `no_trailing_period_labels`,
  `numeric_columns_are_int64`, `target_has_no_missing`.
- Checksums (`checksums_match`, all `true`): `data/raw/adult.zip`, `data/raw/adult.data`,
  `data/raw/adult.test`, `data/raw/adult.names`, `data/splits/train.csv`, `data/splits/holdout.csv`.
- `all_checks_passed: true`.

## EDA findings → implications (`eda_findings.json`, `reports/phase2_eda.md`)

Reproducibility: `outputs_identical_to_previous` is `true` for `reports/phase2_eda.md` and all five
figures. The EDA report states "The holdout split was **not** read."

All implications below are **recommendations**; the feature engineer decides.

1. **Class imbalance.** `positive_rate` 0.2393 (report: `<=50K` 29,724 / 76.1%, `>50K` 9,349 / 23.9%;
   always predicting `<=50K` is 76.1% accurate).
   → Evaluation: do not select models by accuracy; use ROC-AUC and PR-AUC (average precision) as
   primary, report F1/precision/recall/balanced accuracy, compare against `DummyClassifier`, use
   `StratifiedKFold`. Decision threshold should come from out-of-fold training predictions.
2. **Missingness is informative for `workclass`/`occupation`.** Positive rate when missing vs present:
   `workclass` 0.0963 vs 0.2478; `occupation` 0.096 vs 0.2479; `native-country` 0.2606 vs 0.2389.
   Report: `workclass` and `occupation` missing together in 2,201 rows; `occupation` missing alone in
   7 rows, all `Never-worked`.
   → Preprocessing: impute categorical missing values with a constant `Missing` category (inside the
   Pipeline), not the most frequent value, so the signal is preserved.
3. **Zero-inflated, skewed, top-coded capital features.** `zero_share`: `capital-gain` 0.917,
   `capital-loss` 0.9543; `capital_gain_topcoded_99999` 190.
   → Preprocessing: scale inside the Pipeline; a log1p transform and/or "has capital gain/loss"
   indicator could be considered for linear models (stateless, not target-derived); tree models are
   insensitive. Keep the 99999 rows (top-coding, not error).
4. **Correlations with target (Spearman).** `education-num` 0.3281, `capital-gain` 0.2798, `age` 0.27,
   `hours-per-week` 0.2697, `capital-loss` 0.1441, `fnlwgt` -0.0087. Strongest pairwise among numeric
   model features: `education-num`–`hours-per-week` |ρ| = 0.164.
   → Features: keep `age`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`;
   `fnlwgt` carries no signal and is excluded (D2). Multicollinearity among numeric features is not a concern.
5. **Redundant column.** `education_maps_one_to_one: true`.
   → Features: keep only `education-num`; drop `education` (CLAUDE.md rule 9).
6. **Rare categories (< 10 rows in train).** `workclass`: `Never-worked` (n=7); `native-country`:
   `Holand-Netherlands` (n=1). `native-country` has 42 categories, `United-States` 89.7%.
   → Preprocessing: one-hot encoding with rare-category grouping (e.g. `min_frequency` 10) and
   `handle_unknown` safe handling, learned on training folds only — within CV folds more categories
   may fall below the threshold, so category lists must not be fixed from these EDA counts.
7. **Strong categorical predictors.** `relationship` (`Wife` 47.2%, `Husband` 44.9%, `Own-child` 1.5%
   >50K) and `marital-status` (`Married-civ-spouse` 44.7%, `Never-married` 4.5%); `occupation`
   (`Exec-managerial` 47.5%, `Priv-house-serv` 1.6%).
   → Features: keep `workclass`, `marital-status`, `occupation`, `relationship`, `native-country`.
8. **Fairness context only.** `positive_rate_by_sex`: `Female` 0.1103, `Male` 0.3031. Race positive
   rates range from `Asian-Pac-Islander` 26.0% (n=1,215) to `Other` 11.7% (n=334).
   → `sex` and `race` stay out of model features (D3) but are needed for subgroup analysis.
   `relationship` (`Husband`/`Wife`) is a strong proxy for sex, so excluding `sex` does not remove
   sex information; the fairness analysis must examine this.

Recommended feature set (matches the EDA report §6): numeric `age`, `education-num`, `capital-gain`,
`capital-loss`, `hours-per-week`; categorical `workclass`, `marital-status`, `occupation`,
`relationship`, `native-country`. Excluded: `income`, `fnlwgt`, `sex`, `race`, `row_id`, `source`,
`education`.

## Issues found

None. All acquisition, cleaning and checksum checks passed, missingness is limited to the expected
columns, and the regenerated EDA outputs are byte-identical to the previous ones.

Informational notes (not failures):
- 4 duplicate groups have conflicting labels (identical attributes, different income); they are kept
  (D8) and set a small irreducible-error floor.
- `reports/phase2_eda.md` still says "Generated by `python scripts/run_phase2.py`" although it was
  regenerated here by the EDA skill script; content is identical, only the provenance line is generic.
