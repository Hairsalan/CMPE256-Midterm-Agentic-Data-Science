# Mechanical leakage audit (script output)

Produced by `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py`. The holdout file was hashed only; its contents were not read.

**Verdict: go**

| Check | Result |
|---|---|
| checksums_unchanged | PASS |
| code_reads_only_training_split | PASS |
| no_holdout_references_in_analysis_code | PASS |
| no_direct_fit_calls_in_src | PASS |
| all_models_are_pipeline_with_columntransformer_first | PASS |
| no_excluded_column_in_model_input | PASS |
| preprocessing_fit_only_on_training_folds | PASS |
| shuffled_target_falls_to_chance | PASS |
| reported_metrics_reproduce_independently | PASS |
| selected_model_beats_baseline | PASS |

- Shuffled-target CV ROC-AUC: 0.5034
- Max |difference| between independently recomputed and reported CV metrics: 4.97e-07
- Rows seen by preprocessing fits per fold: [31258, 31258, 31258, 31259, 31259]
- read_split calls found: 7, non-train: 0
- Direct fit calls for manual review: `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py:111`, `.claude/skills/model-preprocessing/scripts/check_preprocessing.py:56`, `.claude/skills/model-preprocessing/scripts/check_preprocessing.py:66`
- Holdout references in tests (disclosure; split-integrity checks only): `tests/test_data.py:151`, `tests/test_data.py:219`, `tests/test_data.py:221`, `tests/test_data.py:221`, `tests/test_phase2.py:262`, `tests/test_phase3.py:131`, `tests/test_phase3.py:143`, `tests/test_phase3.py:143`
- WARNING: Direct .fit calls exist outside src/ (skill scripts); review that each fits on a training fold or training split only.
