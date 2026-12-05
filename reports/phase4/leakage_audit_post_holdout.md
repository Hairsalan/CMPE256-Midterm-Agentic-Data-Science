# Mechanical leakage audit, stage post-holdout (script output)

Produced by `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py`.

**Mechanical verdict: go** (37 of 37 checks pass)

| Check | Result |
|---|---|
| data_checksums_unchanged | PASS |
| code_reads_only_training_split | PASS |
| holdout_file_named_only_by_split_creation_and_controlled_evaluation | PASS |
| no_unapproved_direct_fit_calls_in_src | PASS |
| read_split_refuses_the_holdout | PASS |
| all_models_are_pipeline_with_columntransformer_first | PASS |
| model_input_is_exactly_the_10_features | PASS |
| no_excluded_column_or_group_id_in_model_input | PASS |
| project_groups_equal_independent_groups | PASS |
| no_duplicate_group_crosses_cv_folds | PASS |
| final_workflow_uses_stratified_group_kfold_5_seed_42 | PASS |
| grouped_cv_without_groups_is_refused | PASS |
| preprocessing_fit_only_on_training_folds | PASS |
| shuffled_target_falls_to_chance | PASS |
| all_seven_metrics_reported_with_mean_and_std | PASS |
| reported_grouped_cv_metrics_reproduce_independently | PASS |
| baseline_included_and_beaten | PASS |
| selected_model_follows_rule_on_training_cv | PASS |
| oof_predictions_cover_training_rows_only | PASS |
| oof_predictions_reproduce_independently | PASS |
| threshold_rederived_from_training_oof_only | PASS |
| metric_function_matches_sklearn | PASS |
| exactly_one_logged_holdout_access | PASS |
| holdout_checksum_recorded_equals_observed_equals_current | PASS |
| access_authorized_by_critic_go | PASS |
| final_config_unchanged_since_access | PASS |
| model_and_threshold_unchanged_since_access | PASS |
| source_code_unchanged_since_access | PASS |
| refit_model_matches_logged_fingerprint | PASS |
| predictions_unchanged_since_access | PASS |
| predictions_cover_holdout_rows_once | PASS |
| saved_labels_use_the_frozen_threshold | PASS |
| reported_holdout_metrics_recompute_from_saved_predictions | PASS |
| bootstrap_cis_recompute_from_saved_predictions | PASS |
| subgroup_results_recompute_from_saved_predictions | PASS |
| subgroups_cover_sex_race_age_band | PASS |
| second_holdout_access_is_refused | PASS |

- Groups crossing CV folds (per fold): [0, 0, 0, 0, 0]
- Shuffled-target grouped-CV ROC-AUC: 0.504
- Max |difference|, recomputed vs reported grouped-CV metrics: 4.80e-07
- OOF predictions max |difference| vs independent recomputation: 0.00e+00
- Threshold: config 0.35, re-derived 0.35
- Direct fit calls for manual review: `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py:145`, `.claude/skills/model-preprocessing/scripts/check_preprocessing.py:58`, `.claude/skills/model-preprocessing/scripts/check_preprocessing.py:68`, `src/adult_income/holdout.py:96`
- Holdout file named in tests (disclosure; hashing/guard tests only): `tests/test_data.py:222`, `tests/test_data.py:224`, `tests/test_data.py:224`, `tests/test_phase2.py:262`, `tests/test_phase3.py:133`, `tests/test_phase3.py:145`, `tests/test_phase3.py:145`, `tests/test_phase4.py:287`, `tests/test_phase4.py:210`, `tests/test_phase4.py:216`, `tests/test_phase4.py:220`, `tests/test_phase4.py:289`, `tests/test_phase4.py:193`
- Source files changed since the holdout access: none
