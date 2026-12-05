<!-- Saved verbatim by the Supervisor from the critic subagent's final report (post-holdout audit; transcript subagents/agent-a45b941d39c0b9b0a.jsonl). The critic is read-only. Edited only to replace one absolute local scratchpad path; content otherwise unchanged. -->

# Critic report: Phase 4 post-holdout audit (STEP 6)

The holdout results are genuine and reproducible, and no blocking problems were found. The holdout was read exactly once, under a GO verdict, and its checksum matches the recorded value. The model, threshold, config and source code did not change after that read. Every reported number recomputes exactly from the saved predictions.

I worked read-only and modified no project files. The only file written by my commands is the audit script's own output pair (`reports/phase4/leakage_audit_post_holdout.json` and `.md`); my verification script is in the scratchpad. I never opened or parsed `data/splits/holdout.csv`. The only access was the audit script's hashing, plus its second-access refusal check, which raises before any read (holdout.py:102-103). I did not run `evaluate_holdout.py`. A plain `sha256sum` that named the holdout file was denied by permissions, so the current holdout hash comes from the audit script.

## Checks run

1. **Audit script:** `.venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py --stage post-holdout`
   - Output: `stage post-holdout: verdict go; failed: []`.
   - `reports/phase4/leakage_audit_post_holdout.json`: all 37 checks are true, including these 15 post-holdout checks:
     - `exactly_one_logged_holdout_access`
     - `holdout_checksum_recorded_equals_observed_equals_current`
     - `access_authorized_by_critic_go`
     - `final_config_unchanged_since_access`
     - `model_and_threshold_unchanged_since_access`
     - `source_code_unchanged_since_access` (`source_files_changed_since_access: []`)
     - `refit_model_matches_logged_fingerprint`
     - `predictions_unchanged_since_access`
     - `predictions_cover_holdout_rows_once`
     - `saved_labels_use_the_frozen_threshold`
     - `reported_holdout_metrics_recompute_from_saved_predictions`
     - `bootstrap_cis_recompute_from_saved_predictions`
     - `subgroup_results_recompute_from_saved_predictions`
     - `subgroups_cover_sex_race_age_band`
     - `second_holdout_access_is_refused`
   - The training-side checks are unchanged from the gate: `max_abs_difference_vs_reported` 4.8e-07, `oof_max_abs_difference` 0.0, threshold re-derived 0.35, shuffled-target ROC-AUC 0.504.
2. **My own hashes (`sha256sum`, holdout excluded):** each one equals the value in `reports/phase4/holdout_access_log.json`.
   - config `35dc0461…e329a0`: equals the gate value I recorded in 04.
   - `04_critic_pre_holdout.md` `af35a50d…b309`: equals `authorized_by.sha256`, so the Supervisor's path edit happened before the access.
   - predictions `22ebdac0…e947f7`
   - train.csv `7dbe6a0e…69cf`
   - holdout.py, final.py, evaluation.py, models.py, features.py, data.py and split.py: each equals its `source_sha256` entry.
3. **File times (`ls --full-time`), all in local time:**
   - Latest src edit: skill_tools.py at 21:15:34.
   - Config: 21:40:01.
   - Gate report 04: 21:45:59.
   - Access: 21:46:18 local, which is 05:46:18 UTC as logged.
   - Holdout outputs: 21:46:38.
   - The access log and holdout outputs were not modified by the post-holdout audit.
4. **Independent recomputation** (the critic's own session-scratchpad script `verify_post.py`, outside the repository). It reads only the predictions CSV, metrics JSON, subgroups CSV, config, model_selection.json, OOF CSV and train.csv `row_id`. It calls sklearn directly and uses its own bootstrap and age-band code.
   - **Rows:** 9769 rows, 9769 unique row_ids, 2338 positives, no NaN.
   - **Disjoint from training:** the holdout row_ids share 0 rows with the 39073 train row_ids. Together they cover exactly 48842 ids (0..48841), which matches `data/checksums.json` `row_counts`.
   - **Labels:** `y_pred == (y_score >= 0.35)` for every row. Thresholds 0.30, 0.34, 0.36 and 0.5 each fail, so the frozen 0.35 was used.
   - **Overall metrics:** max |diff| from the reported JSON is 0.0. The confusion matrix is TN 6467 / FP 964 / FN 651 / TP 1687, identical to the reported one.
   - **Bootstrap CIs:** my own 1000-resample percentile bootstrap (default_rng(42)) differs from `bootstrap_ci_95` by at most 0.0.
   - **Subgroups:** all 13 rows (sex, race, age_band) recompute. Counts, TN/FP/FN/TP and `small_group` match exactly; max metric |diff| is 4.9e-07, which is the CSV's 6-decimal rounding.
5. **Refit fingerprint:** I refit the final model myself via `fit_final_pipeline(config, read_split('train'))`. The fingerprint `ed726b4a…bf7bb` equals the logged `model_fingerprint_sha256`. The params match the config and the inputs are exactly the 10 model features.
6. **Tests:** `.venv/Scripts/python.exe -m pytest -q` gives **109 passed, 1 skipped** (65 s).
   - The post-holdout tests that were skipped at the gate now run and pass: test_phase4.py:285 (access exactly once, checksums equal) and :293 (metrics recompute).
   - The remaining skip is test_phase4.py:303/307: `06_critic_post_holdout.md not produced yet`. It needs this report saved, so the skip is expected.
7. **Git:** `git status --short -- src/ configs/ data/` shows the same set of modified and untracked files as the pre-gate snapshot. `git diff -- data/checksums.json` is empty.
   - Phase 4 is uncommitted, so git cannot show "changes since the gate" directly. The SHA-256 comparison against the access log is the evidence.

## Code reviewed (file:line evidence)

**holdout.py: the gate and the single access**
- :102-103: `evaluate_once` refuses if any access is logged. This runs before any read, so the audit's refusal test at audit_leakage.py:281-286 did not touch the data. The log still has one entry, with mtime 21:46:18.
- :104-106: requires the critic GO verdict. The verdict regex is at :38 and the last matching line wins (:63-69).
- :93-94: checks the model params against the frozen config.
- :111: `fit_final_pipeline` fits on the training split. :96 is the only direct `.fit` in src, and it runs before the single `read_bytes` at :115.
- :116-133: hashes those same bytes, writes the log before use (:129), and aborts on a mismatch.
- :135-141: predicts and saves the predictions, including `row_id`, `y_true`, `y_score`, `y_pred` and `sex`/`race`/`age` for subgroups.
- :143-146: logs the predictions' SHA-256.
- :147 and :150-179: every metric, CI and subgroup is computed from the saved CSV. :156 checks the hash and :160-161 check the config. Nothing tunes the model.

**evaluate_holdout.py**
- :26-41: calls `evaluate_once` once and writes a skill stamp. There is no retry logic.

**evaluation.py**
- :42-59: the metrics use sklearn with `labels=[0,1]`.
- :25-26: fixed age bins. `pd.cut` is right-inclusive, so (16,24] is 17-24. My own banding agrees.
- :107-122: percentile bootstrap seeded with `RANDOM_SEED`.
- :84-104: subgroups use the same threshold.

**audit_leakage.py:228-286 (post_holdout)**
- Compares the recorded, observed and current holdout hashes, the approval-file hash, the config hash, the source fingerprints and a refit fingerprint.
- Recomputes the metrics, CIs and subgroups from the saved predictions only.

**Other files**
- features.py, models.py, final.py, data.py and split.py have the same hashes as at access time, and their mtimes are earlier than the gate. My pre-holdout line-by-line review (04, Code reviewed 1-9) therefore still applies unchanged.

**Direct `.fit` calls listed by the audit**
- audit_leakage.py:145: preprocessor fit on the training split, only to read feature names.
- check_preprocessing.py:58 and :68: fit on `X.iloc[tr]` (training folds).
- holdout.py:96: fit on the full training split before the holdout read.
- None of them fits on holdout data.

**Test references to the holdout**
- The new item at test_phase4.py:289 is `sha256(SPLIT_DIR / "holdout.csv")`, a hash only.
- All other entries are as reviewed at the gate: hashes, in-memory partition rebuilds from raw data, an AST scan, and fake holdouts built from training rows.
- None of them parses the saved holdout file.

## Claims verified (05_modeling_agent_holdout.md)

| Claim | Source checked | Result |
|---|---|---|
| Exactly 1 access at 2026-12-05T05:46:18+00:00; recorded = observed = `5ba9aa2e…deb9`; checksum_match true | access log; data/checksums.json; audit's current-file hash | match |
| Authorizing file SHA-256 `af35a50d…b309` equals the file on disk | my sha256sum | match |
| Config SHA-256 in the log equals the gate value `35dc0461…e329a0` | my sha256sum; my 04 report line 35 | match |
| Model fingerprint `ed726b4a…bf7bb` | my own refit on train.csv | match |
| Predictions SHA-256 `22ebdac0…e947f7` | my sha256sum; log | match |
| Holdout accuracy 0.8346811342000204, BA 0.7959150330747468, precision 0.6363636363636364, recall 0.7215568862275449, F1 0.6762878332331128, ROC-AUC 0.9011224623824615, AP 0.7543356835286301 | sklearn recomputation from the predictions CSV | match (diff 0.0) |
| Confusion matrix TN 6467 / FP 964 / FN 651 / TP 1687; 2651 predicted positives; 9769 rows, 2338 positives | sklearn recomputation | match |
| 95% CIs, e.g. F1 0.6608–0.6910, ROC-AUC 0.8944–0.9074, BA 0.7856–0.8059 | independent bootstrap | match (diff 0.0) |
| OOF at 0.35: 0.8418 / 0.8067 / 0.6486 / 0.7394 / 0.6911 / 0.9062 / 0.7664; gaps -0.0071 … -0.0179; OOF outside the CI only for BA and F1 | recomputed from phase4_oof_predictions.csv; model_selection.json | match |
| Subgroups: Female FPR 0.047 vs Male 0.183; Amer-Indian-Eskimo TP 7 / FN 2 / FP 7; Other TP 7 / FN 4 / FP 2; 17-24 TP 12 / FN 8 / FP 19; 45+ FPR 0.233 / 0.231 / 0.230 | own subgroup recomputation; subgroups CSV | match |

## Findings

**Blocking:** none.

**Non-blocking:**
1. **No DummyClassifier result on the holdout.** The 05 handoff, observation 8, discloses this. CLAUDE.md rule 6 asks for a baseline comparison, which currently comes from grouped CV only.
   - A most-frequent baseline can be derived from the saved `y_true` without reopening the holdout: accuracy = 1 − 2338/9769 ≈ 0.7607, ROC-AUC 0.5, recall/F1 0.
   - Recommend stating this in the final report and labelling it as derived from the saved predictions.
2. **Wrong hash suffix in my own 04 report.** At 04_critic_pre_holdout.md:37 I abbreviated the final.py hash as `36ef1489…8b03`. The correct suffix is `…56b9`; `8b03` belongs to split.py.
   - The prefix is right, and the full hash in the log equals the current file.
   - This is a documentation typo only. The file cannot be edited now without changing the approval hash, so record the correction here.
3. **No CIs for subgroup metrics.** Small groups (Amer-Indian-Eskimo n=84, Other n=72) and 17-24, which has only 20 positives, are unstable. The handoff discloses this.

**Observations:**
- **Generalisation looks genuine.**
  - Holdout ROC-AUC 0.9011 is slightly below OOF 0.9062, and every metric drops a little (-0.005 to -0.018). This is the expected pattern, not a too-good result.
  - The holdout positive rate (0.23933) matches training (0.23927). The mean holdout score is 0.2363.
  - The lowest per-fold OOF F1 (0.6746) is below the holdout F1 (0.6763).
- **The CI is not sensitive to the bootstrap seed.** With seed 7, the F1 CI is [0.6616, 0.6909], compared with the reported [0.6608, 0.6910].
- **Fairness.** Male FPR is 0.183 and Female FPR is 0.047. The ages 45+ have FPR of about 0.23. Sex and race are excluded as features, but relationship and native-country act as proxies (gate observation). The final report should discuss this.
- **No re-runs.** `report_from_saved_predictions` rewrites the outputs if called again. It is deterministic, and the output mtimes (21:46:38) show no re-run since the access.

## Verdict

GO. All five required properties are confirmed with independent evidence.
1. **One access.** The log has exactly one entry with status `predictions saved`, authorized by a GO file whose hash equals the current file. A second access is refused at holdout.py:102-103, before any read.
2. **Checksums.** The `data/checksums.json` value, the logged recorded and observed values, and the current file hash are all `5ba9aa2e…deb9`.
3. **Reported numbers.** Every reported metric, the confusion matrix, all 14 CI bounds and all 13 subgroup rows recompute from the saved predictions. My independent sklearn and bootstrap code gives 0.0 difference; the subgroup CSV differs only by 6-decimal rounding.
4. **No changes after the access.**
   - The config hash equals the gate value and the current file.
   - All 12 source hashes are unchanged, and every src mtime predates the gate.
   - My own refit reproduces the logged model fingerprint.
   - Threshold 0.35 and LogisticRegression are unchanged.
5. **Genuine results.**
   - The predictions cover exactly the 9769 holdout row_ids, disjoint from training and together making up all 48842 rows.
   - The labels use exactly the frozen 0.35 threshold.
   - The results sit plausibly just below the training OOF estimates.

The test suite passes (109 passed, 1 expected skip). The non-blocking items are about documentation and reporting completeness, not leakage or wrong numbers.

VERDICT: GO
