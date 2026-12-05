# Phase 4: Leakage Audit (pre-holdout gate and post-holdout audit)

The Phase 4 workflow was audited twice by the independent **Critic** agent, which is read-only (no Write/Edit tools). Each audit combined two kinds of evidence:

1. the mechanical audit script from the `leakage-auditing-reporting` skill (`.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py --stage pre-holdout|post-holdout`);
2. the critic's own review of the code with file:line evidence, its independent recomputation with sklearn, verification of numeric claims from the handoffs, and a run of the test suite.

| Audit | Mechanical audit | Critic verdict | Report |
|---|---|---|---|
| Pre-holdout gate (step 4) | **23 / 23 checks pass** (`reports/phase4/leakage_audit_pre_holdout.{json,md}`) | **GO** (no blocking findings) | `reports/phase4/04_critic_pre_holdout.md` |
| Post-holdout audit (step 6) | **37 / 37 checks pass** (`reports/phase4/leakage_audit_post_holdout.{json,md}`) | **GO** (no blocking findings) | `reports/phase4/06_critic_post_holdout.md` |

Both critic reports are the critic's final messages, saved verbatim by the Supervisor from the subagent transcripts. Each has a header comment recording the only change made: absolute local paths were replaced with repository-relative ones. For 04 this happened *before* the holdout access, so the hash recorded in the access log (`af35a50d…b309`) is the hash of the edited file; the post-holdout critic checked this match. The holdout evaluator reads its gate from the last `VERDICT:` line of 04, and that line reads `VERDICT: GO`.

## 1. Pre-holdout gate: what was verified

| Required property | Evidence (mechanical check / critic review) |
|---|---|
| No target leakage | `model_input_is_exactly_the_10_features` and `no_excluded_column_or_group_id_in_model_input` both PASS (based on the fitted output feature names). The critic confirmed `features.py:18-31,40,66-69`: `MODEL_FEATURES` has 10 columns; `income`, `fnlwgt`, `sex`, `race`, `row_id`, `source` and `education` are excluded; `remainder="drop"`; no target-derived feature. |
| No preprocessing leakage | `preprocessing_fit_only_on_training_folds` PASS: a spy step recorded fit rows `[31258, 31258, 31258, 31258, 31260]`, which are the training-fold sizes. `all_models_are_pipeline_with_columntransformer_first` PASS. Shuffled-target grouped-CV ROC-AUC is 0.504 (chance level). Every direct `.fit` was reviewed: `audit_leakage.py:145` (feature names only), `check_preprocessing.py:58,68` (training folds) and `holdout.py:96` (full training split, before the holdout read). |
| No duplicate group crosses CV folds | `no_duplicate_group_crosses_cv_folds` PASS with crossings per fold `[0, 0, 0, 0, 0]`. `project_groups_equal_independent_groups` PASS: an independent row-hash grouping of the 14 attributes gives the same partition. `final_workflow_uses_stratified_group_kfold_5_seed_42` PASS. `grouped_cv_without_groups_is_refused` PASS, so there is no silent fallback to ordinary StratifiedKFold. Conflicting-label duplicates share a group (critic cites `test_phase4.py:65-71`). |
| Training-only model selection | `reported_grouped_cv_metrics_reproduce_independently` PASS: max \|difference\| is 4.80e-07, which is the 6-decimal CSV rounding. `selected_model_follows_rule_on_training_cv` PASS. |
| Training-only threshold selection | `oof_predictions_cover_training_rows_only` PASS. `oof_predictions_reproduce_independently` PASS with max \|difference\| 0.0. `threshold_rederived_from_training_oof_only` PASS: config 0.35, re-derived 0.35. |
| Baseline included | `baseline_included_and_beaten` PASS: DummyClassifier ROC-AUC 0.5000 and AP 0.2393, against LogisticRegression 0.9063 and 0.7667. |
| Metrics correct | `all_seven_metrics_reported_with_mean_and_std` PASS. `metric_function_matches_sklearn` PASS (tolerance 1e-12). The critic recomputed the OOF confusion matrix at 0.35 (TN 25,979 / FP 3,745 / FN 2,436 / TP 6,913) and at 0.5 independently. |
| Holdout not accessed | `holdout_not_yet_accessed` PASS: no access log and no holdout predictions. `read_split_refuses_the_holdout` PASS. `code_reads_only_training_split` PASS. `holdout_file_named_only_by_split_creation_and_controlled_evaluation` PASS. `data_checksums_unchanged` PASS. |
| Required features excluded | `feature_audit.json` reports `every_column_accounted_for: true` and `unaccounted_columns: []`. `excluded_columns_have_no_effect` is true in all 5 folds. |

The critic also reviewed the gate logic in `holdout.py` before it ran:

| Lines | What the code does |
|---|---|
| `:102-103` | Refuses if any access is already logged |
| `:104-106` | Requires GO |
| `:93-94` | Checks the parameters against the config |
| `:111` before `:115` | Fits the model before the single read |
| `:129` | Writes the log before the data is used |
| `:130-133` | Aborts on a checksum mismatch |
| `:147`, `:150-179` | Computes all metrics from the saved predictions |

The critic verified 12 numeric claims from the three handoffs against the JSON and CSV outputs; all matched. The test suite at the gate gave **107 passed, 3 skipped**; the 3 skipped tests need post-holdout artifacts.

**Non-blocking findings at the gate**, and how each was handled:

1. **Gate binding.** `evaluate_once` does not itself compare the config with the gate. The critic recorded the gate fingerprint (config `35dc0461…e329a0`); the access log later showed the same value, and the post-holdout critic confirmed it.
2. **Verdict parsing** takes the last `VERDICT:` line. The report was saved verbatim and its last line is the verdict.
3. **The OOF F1 is slightly optimistic**, because the threshold was chosen on the same predictions. The F1 curve is flat between 0.30 and 0.39.
4. **D19b, `log1p` not adopted**, is a modelling limitation, not leakage.
5. **Unseen categories** in folds without an infrequent bucket are encoded as all zeros. This causes no error and no leakage.

## 2. The single holdout evaluation (step 5, for context)

The Modeling Agent ran `.claude/skills/model-evaluation/scripts/evaluate_holdout.py` once, and it exited with code 0. The access log `reports/phase4/holdout_access_log.json` contains one entry:

| Field | Value |
|---|---|
| Access number | 1 |
| Accessed at | 2026-12-05T05:46:18+00:00 |
| Recorded SHA-256 | `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9` |
| Observed SHA-256 | `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9` |
| Checksum match | true |
| Authorized by | 04 (sha256 `af35a50d…`, verdict GO) |
| Config SHA-256 | `35dc0461…e329a0`, equal to the gate value |
| Model fingerprint | `ed726b4a…bf7bb` |

All other numbers are computed from `reports/phase4_holdout_predictions.csv`; see `reports/phase4_holdout_evaluation.md`.

## 3. Post-holdout audit: what was verified

| Required property | Evidence |
|---|---|
| Holdout evaluated only once | `exactly_one_logged_holdout_access` PASS. `second_holdout_access_is_refused` PASS: `holdout.py:102-103` raises before any read, so the refusal test did not touch the data. Output modification times (21:46:38 local) show no re-run. |
| Checksum matches the original | `holdout_checksum_recorded_equals_observed_equals_current` PASS. `data/checksums.json`, the logged recorded value, the logged observed value and the current file hash are all `5ba9aa2e…deb9`. `git diff -- data/checksums.json` is empty. |
| Saved predictions match the reported results | `reported_holdout_metrics_recompute_from_saved_predictions`, `bootstrap_cis_recompute_from_saved_predictions` and `subgroup_results_recompute_from_saved_predictions` all PASS. The critic's own sklearn and bootstrap code gave max \|difference\| **0.0** for the 7 metrics, the confusion matrix and all 14 CI bounds, and ≤ 4.9e-07 (CSV rounding) for the 13 subgroup rows. |
| No model or threshold change after the evaluation | `final_config_unchanged_since_access`, `model_and_threshold_unchanged_since_access`, `source_code_unchanged_since_access` (changed files: none) and `refit_model_matches_logged_fingerprint` all PASS. The critic's own refit reproduces fingerprint `ed726b4a…bf7bb`, and all 12 `src/` hashes equal the logged values. |
| Results genuine | `predictions_cover_holdout_rows_once` PASS: 9,769 unique row_ids, disjoint from the 39,073 training ids, together covering 0..48841. `saved_labels_use_the_frozen_threshold` PASS: `y_pred == (y_score >= 0.35)` for every row, and 0.30, 0.34, 0.36 and 0.5 all fail that test. Holdout ROC-AUC 0.9011 sits just below the OOF value of 0.9062, and every metric falls by 0.005–0.018, the expected pattern. |

The critic verified 10 numeric claims from `05_modeling_agent_holdout.md`; all matched. The test suite after the access gave **109 passed, 1 skipped**. The skipped test checks the 06 report itself and runs once that report is saved; see the final test run below.

**Non-blocking findings after the holdout**, and how each was handled:

1. **No DummyClassifier result on the holdout.** The Supervisor added an addendum to `reports/phase4_holdout_evaluation.md`. It derives the most-frequent baseline from `y_true` in the saved predictions, without re-reading the holdout: accuracy 0.7607, balanced accuracy 0.5000, F1 0.0000, ROC-AUC 0.5000, AP 0.2393.
2. **Typo in the gate report.** The critic's own 04 report abbreviates the `final.py` hash as `36ef1489…8b03`; the correct suffix is `…56b9`. The full hash in the access log equals the current file. 04 is not edited, because its hash is bound into the access log; the correction is recorded here.
3. **No subgroup confidence intervals.** The small race groups (n = 84, n = 72) and the 17–24 age band (20 positives) are unstable. This is stated in the holdout report.

## 4. Supervisor disclosures and development findings

- **Smoke runs during development.** The Supervisor (main session) ran the training-side Phase 4 scripts and the pre-holdout audit while developing them, then deleted their outputs so the agents would regenerate them. The holdout evaluation was never run during development. The training-side outputs are deterministic (the modeling agent's second run was identical, and the audit's OOF difference is 0.0), so the smoke runs could not influence the results. The gate critic judged the current state consistent with this disclosure.
- **The first smoke audit returned FIX-FIRST, and it was fixed before the agent run.**
  1. The audit's independent grouping numbered the groups differently. `StratifiedGroupKFold(shuffle=True)` assigns folds from the group label values, so the reproduced folds differed: metrics by up to 8.5e-3 and OOF scores by up to 0.21. Fix: the audit now checks that the two groupings define the *same partition*, then reproduces the folds with the project's labels.
  2. The auditor flagged its own `read_split("holdout")` guard test; the auditor file is now excluded from that scan.
  3. A docstring in `verify_acquisition.py` named the holdout file and was reworded.
- **Holdout bytes are hashed, never parsed.** Checksum checks and two tests hash the holdout file. `verify_acquisition.py` and `tests/test_data.py` rebuild the holdout *partition* in memory from the raw UCI files, and use it only for row-id disjointness, size and stratification checks (D17).
- **Deny rule.** `.claude/settings.json` denies `Read(**/holdout.csv)`. This also blocked the post-holdout critic's plain `sha256sum` of the holdout file; the critic disclosed this and used the audit script's hash instead.
- **D19.** The feature engineer's `log1p` recommendation (R1) was not adopted, so the audited pipeline is the one that was compared (`docs/plan.md` D19).

## 5. Fairness observations (descriptive; nothing was tuned on them)

`sex` and `race` are excluded from the features, but `relationship` (Cramér's V with sex 0.6476) and `native-country` (Cramér's V with race 0.4049) act as proxies. At the shared threshold 0.35 on the holdout:

- the false-positive rate is 0.183 for men and 0.047 for women;
- the false-positive rate is about 0.23 for each age band from 45 up;
- the 65+ band is selected at a rate of 0.333, against a base rate of 0.195.

Details: `reports/phase4_holdout_subgroups.csv`.
