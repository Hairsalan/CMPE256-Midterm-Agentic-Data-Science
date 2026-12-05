<!-- Saved verbatim by the Supervisor from the critic subagent's final message (trace runs/phase3/step4_critic.jsonl, session a51b312e-15ba-4588-9272-460ba281bfaf). The critic is read-only. -->

I'm issuing a **go** for the pre-holdout gate: there are no blocking findings. Three items must be in place before the one-time holdout run (see Non-blocking 1–3).

## Checks run

| Command | Result |
|---|---|
| `.venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py` | `verdict: go; failed: []`. Wrote `reports/phase3/leakage_audit.json` and `.md`, stamped `"skill": "leakage-auditing-reporting"`. |
| `leakage_audit.json` → `checks` | All 10 pass. Shuffled-target ROC-AUC is 0.5034. Fold fit rows are 31258 ×3 and 31259 ×2. Max difference between recomputed and reported CV metrics is 4.97e-07. |
| `sha256sum` on `train.csv` and the 4 raw files | All 5 match `data/checksums.json`. My first hash command also named `holdout.csv` and was denied by `.claude/settings.json`. The holdout hash check comes only from the audit (`details.checksums."data/splits/holdout.csv": true`). |
| `git status --short`, `git diff --stat HEAD` | Only the two `.gitkeep` deletions differ from HEAD. So the regenerated Phase 2 reports, CSVs and config are byte-identical to the committed ones. |
| `.venv/Scripts/python.exe -m pytest -q` | **83 passed in 31.86s.** |
| One-off script on the training split (no files written, holdout not touched): duplicate groups crossing folds, then `StratifiedKFold` vs `StratifiedGroupKFold` | 75 groups cross. LogisticRegression ROC-AUC 0.906333 vs 0.906266 (+0.000067), AP +0.000288. RandomForest 0.896751 vs 0.895805 (+0.000945), AP +0.001428. |

Disclosure: running pytest as asked executed `tests/test_data.py:151` (`read_split("holdout")`), so the test process parsed the holdout. I did not open, print or summarise it myself.

## Code reviewed

- **`data.py`:** Only stateless cleaning before the split.
  - Parsing uses `?` as the only missing-value marker (`data.py:85-95`).
  - Strings are stripped and the label's trailing period removed (`data.py:97-99`); numeric columns are cast to int (`:100-101`).
  - Labels are validated (`:103-105`) and provenance columns added (`:117-120`).
  - Nothing is fit.
- **`split.py`:** Duplicate groups are an identity grouping on all 14 attributes (`split.py:18`), which rule 1 allows. The split uses `StratifiedGroupKFold(5, shuffle=True, random_state=42)` with stratify on y and groups (`:54-58`); nothing is learned.
- **`prepare_data.py`:**
  - The integrity gate raises if row ids overlap or any group crosses partitions (`:243-245`).
  - Columns and missing values are profiled on the combined data before the split (`:216-237`). This is descriptive only. D10's justification cites training-split numbers (`docs/plan.md:173`).
- **`features.py`:**
  - Features come from an explicit 10-column list (`:18-20`), and `split_features_target` selects only those (`:40`).
  - `EXCLUDED_COLUMNS` covers income, fnlwgt, sex, race, row_id, source and education (`:23-31`).
  - Median imputation and scaling for numerics (`:54-57`); constant `Missing` imputation and `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)` for categoricals (`:58-65`).
  - `remainder="drop"` is set (`:68`).
- **`models.py`:**
  - All three models are wrapped in `build_pipeline` with seed 42 (`:37-43`).
  - CV is `StratifiedKFold(5, shuffle=True, 42)` (`:46-47`), and the full Pipeline is passed to `cross_validate` (`:56-59`).
  - `SCORING`/`METRICS` (`:21-32`) and `compute_metrics` (`:69-78`) have **no balanced accuracy and no confusion matrix**.
- **`train.py`:**
  - Checks the training-split checksum before reading (`:37-43`) and uses CV only, with no direct fit (`:160-161`).
  - The config writer omits `sparse_output=False` from the encoder string (`:75`).
- **`eda.py`:** Reads `read_split("train")` only (`:191`).
- **`skill_tools.py`:** `checksum_status` only hashes files (`:21-32`); the guard aborts if the training split changed (`:35-38`).
- **Direct `.fit` calls flagged by the audit:**
  - `check_preprocessing.py:56` and `:66` fit on `X.iloc[tr]` and `full_features.iloc[tr]`, i.e. training folds only. Acceptable.
  - `audit_leakage.py:99` fits the preprocessor on the whole training split only to read feature names; nothing is scored. Acceptable (training split, not the holdout).
- **Other skill scripts:**
  - `audit_feature_set.py:49-51` keeps preprocessing inside `cross_val_score`.
  - `reproduce_cv.py:34` calls `train.main()`.
  - `evaluate_cv_results.py:28-30` reads only CSV/MD outputs.
  - `profile_training_split.py:25` and `run_training_eda.py:32` read the training split only.
- **Holdout reads in `tests/`:** `test_data.py:151` and `:185-212` assert sizes, row-id disjointness, class rate and group disjointness only. Nothing is fit, predicted or scored on the holdout.
- **Audit coverage gap:** the audit's static scan covers only `src/`, `scripts/` and the skill scripts (`audit_leakage.py:56-57`), not `tests/`. It also only matches literal `"holdout"` strings (`:69-70`).

## Claims verified

| # | Claim (handoff) | Source checked | Result |
|---|---|---|---|
| 1 | 39,073 rows; positive rate 0.23927; missing 2201 / 2208 / 687; 43 duplicate groups covering 88 rows (01) | `data_profile.json` (`rows`, `positive_rate`, `missing_by_column`, `duplicates_within_train`) | match |
| 2 | Single-feature leakage screen: highest is relationship at 0.7809, nothing flagged; Cramér's V relationship→sex 0.6476; Husband\|Male 15807 (02) | `feature_audit.json` | match |
| 3 | Fold 4 has 82 output columns; folds 1–3 train on 31,258 rows (02) | `preprocessing_check.json` `per_fold` | match |
| 4 | LogisticRegression ROC-AUC 0.906333 ± 0.001029, RandomForest 0.896751 ± 0.001282; gap 0.009582 = 7.47 fold-std units (03) | `phase2_model_comparison.csv`, `cv_evaluation.json`, and the audit's independent recompute | match |
| 5 | LogisticRegression has the higher ROC-AUC in every fold (0.906494 / 0.898436, …); RandomForest train ROC-AUC 0.9967–0.9969 (03) | `phase2_cv_folds.csv` rows 7–16 | match |
| 6 | Training SHA `7dbe6a0e…`; versions Python 3.12.10, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5 (03) | `phase2_model_configs.json` and my `sha256sum` | match |
| 7 | Strongest numeric correlation \|ρ\| = 0.164; Asian-Pac-Islander 26.0% (n = 1,215) (01) | `phase2_eda.md:81`, `:59` | match |
| 8 | Supervisor: 75 groups cross folds; ROC-AUC 0.9063 vs 0.9063 and 0.8968 vs 0.8958; AP differences +0.0003 / +0.0014 | My own recomputation (Checks run, last row) | match |

## Findings

**Blocking:** none.
- No preprocessing is fit outside training folds (`preprocessing_fold_only` check passes).
- No excluded column reaches the model.
- No analysis code reads the holdout.
- Every reported CV metric recomputes to within 5e-07, and the outputs are byte-identical to HEAD.

**Non-blocking (items 1–3 must be done before the holdout run):**
1. **Balanced accuracy and the confusion matrix are missing.** `models.py:21-32` and `:69-78` don't produce them, so rule 7 is not met. The CV table lacks balanced accuracy mean ± std. More importantly, `compute_metrics` (the function the holdout evaluation would use) lacks both. Add them before the single holdout run so it never has to be repeated. This does not affect model selection, which uses ROC-AUC.
2. **The decision threshold is still 0.5** (`train.py:83`, D11). Rule 5 requires a threshold chosen from out-of-fold training predictions before holdout evaluation.
3. **The ungrouped-CV decision is not recorded** in `docs/plan.md` (the log ends at D11), which CLAUDE.md requires. It should be logged as a new decision (D12).
4. **The config omits `sparse_output=False`** (`train.py:75`). This is a documentation gap only: it changes the output container, not the values, and `preprocessing_check.json` `pipeline_repr` shows the true setting. Low severity.
5. **The excluded-column test in `check_preprocessing.py:67-69` doesn't alter `education`.** It is covered anyway by `remainder="drop"` and by `test_phase2.py:155`.

**Observations:**
- **Supervisor's ungrouped-CV decision: acceptable.**
  - The bias is smaller than one fold standard deviation for both models (LogisticRegression +0.000067 vs std 0.001029; RandomForest +0.000945 vs 0.001282).
  - It is about 10× smaller than the 0.0096 ranking gap, so the ranking is unchanged.
  - Train/holdout separation is unaffected: `prepare_data.py:243-245` and `test_no_identical_record_crosses_partitions` both pass.
  - Condition: switch to grouped CV before any tuning or out-of-fold threshold selection, and disclose the slight optimism in the final report.
- **`tests/test_data.py` reading the holdout: acceptable before final evaluation.** It is a pass/fail integrity check that informs no feature, model or threshold decision. Caveats:
  - It is redundant with the hash-based `test_split_is_reproducible_from_raw_data` (`:216-221`).
  - It is invisible to the audit scan because `tests/` isn't scanned.
  - It contradicts the "hash-only" stance every time pytest runs.
  - Recommendation: add `tests/` (with an allowlist) to the audit scan, and/or put these tests behind a marker.
- In fold 5, `Holand-Netherlands` is unseen and there is no infrequent bucket, so it is encoded as all zeros. One validation row is affected, with no error and no missing values.
- RandomForest overfits (train ROC-AUC 0.9968 vs 0.8968). This is already disclosed; it is not leakage.

## Verdict: **go**

The mechanical audit passes all ten checks, and my review of the code confirms them. Cleaning before the split is stateless (`data.py:85-120`). The split is stratified, grouped and verified (`split.py:54-58`, `prepare_data.py:243-245`). All learned preprocessing lives inside `Pipeline(ColumnTransformer)` with `remainder="drop"` and is fit only on training folds (the fold-row check matches exactly). The shuffled-target control falls to chance (0.5034). All eight numeric claims I checked match their JSON/CSV sources, including the Supervisor's grouped-CV measurement, which I recomputed independently. pytest passes 83/83. No finding involves leakage, wrong data, or numbers that are unreproducible or made up, so the gate is open.

The go is conditional on the holdout step not starting until three things are done:
- Balanced accuracy and the confusion matrix are added to the evaluation code.
- The threshold is chosen from out-of-fold training predictions, ideally under grouped CV.
- The CV decision is recorded in `docs/plan.md`.

Otherwise the single permitted holdout evaluation would be incomplete or would break rule 5.

Files:
- C:\Users\arsal\Desktop\CMPE256_Midterm\reports\phase3\leakage_audit.json
- C:\Users\arsal\Desktop\CMPE256_Midterm\reports\phase3\leakage_audit.md
- C:\Users\arsal\Desktop\CMPE256_Midterm\src\adult_income\models.py
- C:\Users\arsal\Desktop\CMPE256_Midterm\src\adult_income\train.py
- C:\Users\arsal\Desktop\CMPE256_Midterm\tests\test_data.py
- C:\Users\arsal\Desktop\CMPE256_Midterm\.claude\skills\leakage-auditing-reporting\scripts\audit_leakage.py
- C:\Users\arsal\Desktop\CMPE256_Midterm\docs\plan.md
