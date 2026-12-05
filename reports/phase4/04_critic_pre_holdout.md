<!-- Saved verbatim by the Supervisor from the critic subagent's final report (pre-holdout gate; transcript subagents/agent-a05e1ec8c358f33b4.jsonl). The critic is read-only. Edited only to replace two absolute local paths with repository-relative ones, before the holdout access; content otherwise unchanged. -->

# Critic report: Phase 4 pre-holdout gate (STEP 4)

Project root: the repository root. I worked read-only. The only files written were the audit script's own outputs (reports/phase4/leakage_audit_pre_holdout.json and .md). I did not open or parse data/splits/holdout.csv, and I did not run evaluate_holdout.py.

**Result: the mechanical audit passed all 23 checks, my manual review found no blocking issues, and every numeric claim I checked matches the saved files. Verdict: GO.**

## Checks run

1. `.venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py --stage pre-holdout`
   - Output: `stage pre-holdout: verdict go; failed: []`.
   - reports/phase4/leakage_audit_pre_holdout.json shows 23 of 23 checks true.
   - Key details from that file:
     - `groups_crossing_per_fold` is [0,0,0,0,0].
     - `fold_fit_rows` is [31258,31258,31258,31258,31260]. The spy step was fit only on the training-fold rows.
     - `shuffled_target_roc_auc_mean` is 0.504 (chance level).
     - `max_abs_difference_vs_reported` is 4.8e-07. The residue comes from the CSV's 6-decimal formatting.
     - `oof_max_abs_difference` is 0.0.
     - Threshold: the config says 0.35 and the audit re-derived 0.35.
     - `holdout_not_yet_accessed` is true.
     - All 6 checksums match.
2. `.venv/Scripts/python.exe -m pytest -q`: **107 passed, 3 skipped** in 73 s. The 3 skips are the tests that need real holdout or post-holdout artifacts (test_phase4.py:285, :293, :303). They skip because those files do not exist yet, which is expected.
3. My own recomputation with sklearn, reading only the saved CSV/JSON files and train.csv (output in the Claims section):
   - Both `evidence_sha256` values in the config match the current files.
   - train.csv SHA-256 `7dbe6a0e…69cf` is the same in the config, in data/checksums.json and in the file on disk.
   - The summary CSV matches the per-fold CSV (max diff 6.6e-07, 5 folds per model).
   - The OOF file has 39073 rows, folds 1-5, and its row_id order and labels are identical to train.csv.
   - Re-deriving the F1 threshold from the OOF file gives 0.35 as the single grid maximum.
4. `ls` of reports/ and reports/phase4/ after the audit and pytest:
   - No `holdout_access_log.json`, no `phase4_holdout_*` files.
5. Git and hashes:
   - `git diff -- data/checksums.json` is empty, so the checksum record has not changed since commit.
   - Fingerprints at gate time, for the post-holdout comparison:
     - configs/phase4_final_model.json: `35dc046120d7a8d089b68ffd914c3674a0aae284a38256921eda013af5e329a0`
     - src/adult_income/holdout.py: `81928fc0…f69261`
     - final.py: `36ef1489…8b03`… (full list printed by sha256sum; available on request)

## Code reviewed (file:line evidence)

**1. Target leakage and excluded columns**
- features.py:18-20: `MODEL_FEATURES` contains exactly the 5 numeric and 5 categorical features.
- features.py:23-31: `EXCLUDED_COLUMNS` = income, fnlwgt, sex, race, row_id, source, education.
- features.py:40: X is built as `df[MODEL_FEATURES]`.
- features.py:66-69: `ColumnTransformer` uses explicit column lists with `remainder="drop"`.
- No feature is derived from the target and there is no target encoding.
- The audit check `no_excluded_column_or_group_id_in_model_input` passes, and it inspects the fitted output feature names.
- preprocessing_check.json `excluded_columns_have_no_effect` is true in all 5 folds.

**2. Preprocessing leakage**
- All learned steps live in `build_preprocessor`: median imputer, StandardScaler, constant "Missing" imputer, OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist") (features.py:54-65).
- Every model, including the Dummy, is wrapped by `build_pipeline` (models.py:42-46).
- CV goes through `cross_validate` / `cross_val_predict` (models.py:71; final.py:157).
- Before the split, data.py:97-101 does only stateless work: strip whitespace, `?` to NaN, remove the label period, cast to int.
- split.py:18 and :56-58: the grouping and the split learn nothing from the data.
- The three direct `.fit` calls outside src, plus the one in src:
  - audit_leakage.py:145: fits the preprocessor on the training split, only to read feature names.
  - check_preprocessing.py:58 and :68: fit on `X.iloc[tr]` (training folds only).
  - holdout.py:96: fits on the complete training split, before the holdout is read.
- None of them touches the holdout.

**3. Duplicate groups and CV folds**
- split.py:18 builds groups with `groupby(ATTRIBUTE_COLUMNS, dropna=False).ngroup()`.
- data.py:37: `ATTRIBUTE_COLUMNS` is the 14 original attributes. The target is not in it, and `row_id`/`source` are not in `COLUMNS`.
- Because only attributes are compared, identical records with conflicting labels share a group. This is tested in test_phase4.py:65-71.
- final.py:53: group ids stay a separate Series and are passed only as `groups=` (final.py:107, :157).
- models.py:68-69: a grouped splitter without groups raises `ValueError`, so there is no silent fallback to ungrouped CV. The audit check `grouped_cv_without_groups_is_refused` passes.
- final.py:102-103: training aborts if any group crosses folds.
- The audit's independent row-hash grouping produces the same partition (`project_groups_equal_independent_groups`).
- On the training split: 43 duplicate groups, 4 with conflicting labels, 0 crossings.

**4. Model selection**
- final.py:131-148 selects from `phase4_model_comparison.csv`, which is grouped CV on the training split only (final.py:264).
- The rule is highest ROC-AUC excluding the Dummy, AP must agree, and the winner must beat the Dummy (final.py:136-140).
- The audit independently re-ran grouped CV for all 3 models and matched every mean and std to within 4.8e-07.

**5. Threshold selection**
- final.py:269-271: OOF predictions come from grouped `cross_val_predict` and are saved first. The threshold is then chosen from the re-read saved file.
- Rule: evaluation.py:22 and :68-75 (grid 0.01-0.99, ties go to the value closest to 0.5).
- The audit re-derived 0.35 from its own sklearn loop, and its independently recomputed OOF scores differ by exactly 0.0.

**6. Baseline**
- models.py:42: `DummyClassifier(most_frequent)` sits inside the same Pipeline and appears in the comparison CSV.

**7. Metrics**
- evaluation.py:42-59 computes all seven metrics plus the confusion matrix via sklearn, with `labels=[0,1]`.
- models.py:35-36 `FINAL_SCORING` adds balanced_accuracy for CV.
- The audit check `metric_function_matches_sklearn` passes (tolerance 1e-12).
- Hand-checked tests: test_phase4.py:134-155.

**8. Holdout not accessed, and the gate logic**
- data.py:141-143: `read_split` raises `PermissionError` for anything except "train" (audit check plus test_phase4.py:184).
- Static scan: no non-train `read_split`. The holdout filename appears only in prepare_data.py (split creation) and holdout.py.
- skill_tools.py:22-33 only hashes the holdout.
- holdout.py gate, reviewed:
  - :102-103 refuses if any access is already logged.
  - :104-106 requires the critic verdict to be GO; the verdict regex is at :38 and the last matching line wins (:63-69).
  - :93-94 checks the model params against the frozen config.
  - :111 fits on the full training split before :115 does the single `read_bytes`.
  - :129 writes the log before the data is used.
  - :130-133 aborts on a checksum mismatch, and the attempt still counts as the access.
  - :141 saves the predictions.
  - :147, :150-179 compute all metrics, CIs and subgroups from the saved predictions file, and :156 checks its hash.
  - Nothing is tuned.
  - Tests with a fake holdout made of training rows (test_phase4.py:206-265) cover the GO requirement, the single access, the mismatch abort, and tamper detection.

**9. Feature exclusions**
- Covered in point 1.
- feature_audit.json `every_column_accounted_for` is true and `unaccounted_columns` is [].

**Test references to the holdout (from the audit's disclosure list), reviewed one by one:**
- test_data.py:222/224: hashes a partition rebuilt in memory from raw data, written to tmp_path.
- test_data.py:184: hashes the real file in a loop over the checksums.
- test_phase3.py:145: hashes the real file.
- test_phase3.py:133: a settings-deny string.
- test_phase2.py:262: a negative assertion.
- test_phase4.py:193: an AST scan.
- test_phase4.py:210-220: a fake holdout built from training rows.
- test_phase4.py:287/289: post-holdout checks, currently skipped.
- All of these are split-integrity or guard checks. None parses the saved holdout file.

## Claims verified

| Claim (handoff) | Source checked | Result |
|---|---|---|
| 03: LR grouped-CV ROC-AUC 0.906266 ± 0.004414, RF 0.895805, Dummy accuracy 0.760730, AP 0.239270 | phase4_model_comparison.csv; audit recomputation | match |
| 03: threshold 0.35; pooled OOF F1 0.6910581296546209 (0.6606174876266793 at 0.5); single tied point | sklearn recomputation from phase4_oof_predictions.csv; config | match |
| 03: OOF confusion matrix at 0.35: TN 25979 / FP 3745 / FN 2436 / TP 6913; at 0.5: 27707 / 2017 / 3743 / 5606 | sklearn recomputation | match |
| 03: per-fold F1 at 0.35 [0.697202, 0.693949, 0.692634, 0.674577, 0.696691]; F1 curve 0.30-0.40 | recomputation; threshold_curve.csv | match |
| 03: fold sizes and positives (1870/5945 ×4, 1869/5944), 0 crossings | phase4_cv_fold_distribution.csv; audit `fold_fit_rows` | match |
| 03: n_groups 39028, 43 duplicate groups, 88 rows, 4 conflicting | grouped_cv_run.json | match |
| 03: `evidence_sha256` values for the comparison CSV and OOF CSV | sha256 of the current files | match |
| 03: grouping effect, LR 0.906333 → 0.906266, RF 0.896751 → 0.895805 | phase2_model_comparison.csv vs phase4 CSV | match |
| 01: 39073 rows; 29724 / 9349; missing 2201 / 2208 / 687; 2857 rows with any missing | data_profile.json | match |
| 01: acquisition checks all true; 48842 / 39073 / 9769; 0 groups crossing train/holdout | data_acquisition.json | match |
| 02: relationship–sex Cramér's V 0.6476; native-country–race 0.4049; Husband\|Male 15807; no leakage suspects (max single-feature AUC 0.7809) | feature_audit.json | match |
| 02: scaler fit per fold; excluded columns have no effect in all 5 folds | preprocessing_check.json | match |

## Findings

**Blocking:** none.

**Non-blocking:**
1. Gate binding (holdout.py:102-111).
   - Issue: `evaluate_once` does not check that the config or source being evaluated is the one approved here. It logs `config_sha256` and the source hashes only at access time, and the post-holdout audit compares against that log, not against this gate.
   - Mitigation: compare the access-log values with the fingerprints recorded above. Config `35dc0461…29a0`; train.csv `7dbe6a0e…69cf`; holdout recorded checksum `5ba9aa2e…deb9`.
   - Recommendation: the post-holdout critic should confirm `config_sha256` in the log equals `35dc046120d7a8d089b68ffd914c3674a0aae284a38256921eda013af5e329a0`.
2. Verdict parsing (holdout.py:63-69).
   - The gate takes the last `VERDICT:` line anywhere in the file, not strictly the final line.
   - This is fine as long as the supervisor saves this report verbatim, because its final line is the verdict.
3. Optimism in the reported OOF F1.
   - The threshold is chosen in-sample on the OOF predictions, so the OOF F1 0.6911 is slightly optimistic. The modeling agent discloses this.
   - The F1 curve is flat between 0.30 and 0.39 (within 0.0021 of the maximum).
4. D19b, log1p not adopted.
   - Confirmed in code: features.py:54-57 has no log1p.
   - It is a modeling limitation, not leakage, and it is recorded in docs/plan.md:182.
5. Unseen categories in folds without an infrequent bucket (feature engineer R4).
   - In such folds an unseen category is encoded as all zeros.
   - This causes no error and no leakage.

**Observations:**
- Supervisor disclosure (a), smoke runs whose outputs were deleted:
  - I cannot verify the history directly.
  - The current state is consistent with it: no access log, no holdout predictions, and every Phase 4 output reproduces independently. The training-side outputs are deterministic (run 2 identical, audit OOF diff 0.0), so a prior smoke run cannot have influenced them.
- Supervisor disclosure (b), hashing only:
  - Confirmed: skill_tools.py:22-33 hashes only; test_data.py:184 and test_phase3.py:145 hash the real holdout file without parsing it.
  - Additionally, test_data.py:150-224 and verify_acquisition.py:46-49 rebuild the holdout partition in memory from raw data.
  - They use it only for row-id disjointness, size, stratification gap and hashes. This is disclosed in D17 and is consistent with the Phase 1 integrity checks.
- Supervisor disclosure (c), R1 not adopted: confirmed. See non-blocking item 4.
- RandomForest overfits (train ROC-AUC 0.9968 vs validation 0.8958). It was not selected.
- Excluding sex and race does not remove their information: relationship and native-country are strong proxies. The post-holdout subgroup analysis should report this.
- The project settings deny `Read(**/holdout.csv)` (.claude/settings.json).

## Verdict

GO. All nine required properties are confirmed by independent evidence: the 23-check mechanical audit, my own sklearn recomputation from saved artifacts, and the code review with line references.
- No target or preprocessing leakage.
- Duplicate groups never cross CV folds, with no silent ungrouped fallback.
- Model and threshold were selected only from training-split grouped CV and out-of-fold predictions.
- Dummy baseline included and beaten.
- All seven metrics plus the confusion matrix computed correctly.
- Excluded columns never reach the model.
- The holdout has only been hashed, never parsed.
- holdout.py enforces fit-before-read, a single logged access, and metrics computed from saved predictions.

All handoff numbers I checked match the artifacts exactly. The non-blocking items are about documentation and future audits, not leakage or wrong numbers.

VERDICT: GO
