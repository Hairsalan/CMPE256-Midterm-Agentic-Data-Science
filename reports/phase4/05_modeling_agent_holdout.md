# Phase 4, Step 5: Modeling Agent, One-Time Holdout Evaluation (Task B)

## Skills used

- Skill: `model-evaluation`, step 6 (gated holdout evaluation) and step 7 (reporting).
- Script: `.claude/skills/model-evaluation/scripts/evaluate_holdout.py`
- Exact command, run **once** from the project root, exit code 0, no retry:
  `.venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_holdout.py`
- Console output: `[model-evaluation] wrote reports/phase4/holdout_evaluation.json` and
  `holdout evaluated once: ROC-AUC 0.9011, F1 0.6763`.
- Preloaded skills in context: `model-training`, `model-evaluation`. Task B did not run any
  `model-training` scripts.
- I did not open `data/splits/holdout.csv`. I did not open `reports/phase4_holdout_predictions.csv`
  either. All numbers below come from the five generated reports listed in the task. Training OOF
  values come from `reports/phase4/model_selection.json`, a pre-holdout training artifact.

## Authorization and access log

| Item | Value |
|---|---|
| Authorizing file | `reports/phase4/04_critic_pre_holdout.md`, last line `VERDICT: GO` (checked before running) |
| Authorizing file SHA-256 (log) | `af35a50da2e5bcf2d9006ec425e4f55360fb6ef5c9a06ed3a298c04a4592b309` (same as the file on disk after the run) |
| Accesses logged | **1** (`access_number: 1`; `holdout_evaluation.json` `accesses_logged: 1`) |
| Accessed at (UTC) | 2026-12-05T05:46:18+00:00 |
| Holdout SHA-256 recorded | `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9` |
| Holdout SHA-256 observed | `5ba9aa2e9a90d4f8d7c647b2d699068e83f65028cb83822bc7b4ba1a3cfadeb9` |
| `checksum_match` | `true` |
| Config SHA-256 in log | `35dc046120d7a8d089b68ffd914c3674a0aae284a38256921eda013af5e329a0` |
| Config SHA-256 at the gate (Supervisor) | `35dc046120d7a8d089b68ffd914c3674a0aae284a38256921eda013af5e329a0`: **match**. The file on disk had the same hash before and after the run. |
| Selected model / threshold | LogisticRegression / 0.35 |
| Training rows used to fit | 39,073 (full training split) |
| Model fingerprint SHA-256 | `ed726b4ae1661c8b44aebfabfdec1d2b21342e2921a02d0f3026c5bc4f2bf7bb` |
| Predictions file SHA-256 | `22ebdac031f8138dea71c4af8782fcfc70ee76ae550efdbc314c3d8be7e947f7` |
| Log status | `predictions saved` |

The log also records SHA-256 hashes for all 12 modules in `src/adult_income/` as they were at access time.

## Holdout metrics (threshold 0.35; 9,769 rows, 2,338 `>50K`)

Holdout values and confidence intervals come from `reports/phase4_holdout_evaluation.md` and
`reports/phase4_holdout_metrics.json`. The CIs are 95% percentile bootstrap intervals: 1,000
resamples of the saved predictions, seed 42. Training OOF values are the pooled grouped
out-of-fold metrics at the same 0.35 threshold, from `model_selection.json`
(`oof_metrics_at_threshold`). They match the column in the holdout report. "Gap" means holdout
minus OOF, computed from the full-precision values in the two JSON files.

| Metric | Holdout | 95% bootstrap CI | Training OOF (0.35) | Gap | OOF inside holdout CI |
|---|---:|---:|---:|---:|:---:|
| Accuracy | 0.8347 | 0.8273 – 0.8421 | 0.8418 | -0.0071 | yes |
| Balanced accuracy | 0.7959 | 0.7856 – 0.8059 | 0.8067 | -0.0108 | no |
| Precision | 0.6364 | 0.6172 – 0.6555 | 0.6486 | -0.0123 | yes |
| Recall | 0.7216 | 0.7026 – 0.7398 | 0.7394 | -0.0179 | yes |
| F1 | 0.6763 | 0.6608 – 0.6910 | 0.6911 | -0.0148 | no |
| ROC-AUC | 0.9011 | 0.8944 – 0.9074 | 0.9062 | -0.0051 | yes |
| Average precision | 0.7543 | 0.7377 – 0.7701 | 0.7664 | -0.0121 | yes |

Full-precision holdout values (JSON): accuracy 0.8346811342000204, balanced accuracy
0.7959150330747468, precision 0.6363636363636364, recall 0.7215568862275449, F1 0.6762878332331128,
ROC-AUC 0.9011224623824615, average precision 0.7543356835286301.

For reference, training OOF F1 was 0.6911 at the 0.35 threshold and 0.6606 at 0.5
(`model_selection.json`). Per-fold OOF F1 at 0.35 was [0.697202, 0.693949, 0.692634, 0.674577,
0.696691].

## Confusion matrix (holdout, threshold 0.35)

| | Predicted <=50K | Predicted >50K |
|---|---:|---:|
| **Actual <=50K** | 6,467 (TN) | 964 (FP) |
| **Actual >50K** | 651 (FN) | 1,687 (TP) |

## Subgroup results (same threshold 0.35)

Source: `reports/phase4_holdout_subgroups.csv`. `sex` and `race` are not model features; they are
used only for evaluation. Groups are flagged `small_group = True` when they have fewer than 100
holdout rows. Values are shown to 3 decimals as in the CSV and report.

| Attribute | Group | n | >50K | Base rate | Selection rate | Precision | Recall (TPR) | FPR | F1 | ROC-AUC | Bal. acc. | Small |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| sex | Female | 3,248 | 341 | 0.105 | 0.109 | 0.609 | 0.630 | 0.047 | 0.620 | 0.934 | 0.792 | |
| sex | Male | 6,521 | 1,997 | 0.306 | 0.352 | 0.641 | 0.737 | 0.183 | 0.685 | 0.874 | 0.777 | |
| race | Amer-Indian-Eskimo | 84 | 9 | 0.107 | 0.167 | 0.500 | 0.778 | 0.093 | 0.609 | 0.905 | 0.842 | yes |
| race | Asian-Pac-Islander | 304 | 93 | 0.306 | 0.322 | 0.704 | 0.742 | 0.137 | 0.723 | 0.879 | 0.802 | |
| race | Black | 973 | 127 | 0.131 | 0.129 | 0.619 | 0.614 | 0.057 | 0.617 | 0.940 | 0.779 | |
| race | Other | 72 | 11 | 0.153 | 0.125 | 0.778 | 0.636 | 0.033 | 0.700 | 0.933 | 0.802 | yes |
| race | White | 8,336 | 2,098 | 0.252 | 0.288 | 0.635 | 0.727 | 0.141 | 0.678 | 0.896 | 0.793 | |
| age_band | 17-24 | 1,703 | 20 | 0.012 | 0.018 | 0.387 | 0.600 | 0.011 | 0.471 | 0.917 | 0.794 | |
| age_band | 25-34 | 2,468 | 406 | 0.165 | 0.194 | 0.554 | 0.655 | 0.104 | 0.600 | 0.903 | 0.776 | |
| age_band | 35-44 | 2,466 | 833 | 0.338 | 0.345 | 0.701 | 0.717 | 0.156 | 0.709 | 0.879 | 0.780 | |
| age_band | 45-54 | 1,724 | 677 | 0.393 | 0.433 | 0.673 | 0.743 | 0.233 | 0.706 | 0.841 | 0.755 | |
| age_band | 55-64 | 966 | 316 | 0.327 | 0.408 | 0.619 | 0.772 | 0.231 | 0.687 | 0.856 | 0.771 | |
| age_band | 65+ | 442 | 86 | 0.195 | 0.333 | 0.442 | 0.756 | 0.230 | 0.558 | 0.868 | 0.763 | |

### Small groups and few positives

- Two race groups are flagged small: Amer-Indian-Eskimo (n = 84, 9 positives; TP 7, FN 2, FP 7)
  and Other (n = 72, 11 positives; TP 7, FN 4, FP 2). Their precision, recall and F1 rest on single-digit counts and are unstable.
- Age band 17-24 is not flagged (n = 1,703), but it has only 20 positives (TP 12, FN 8, FP 19). Its
  precision (0.387), recall (0.600) and F1 (0.471) therefore have the same small-count problem.
- The subgroup CSV has no bootstrap CIs. Only the overall metrics have CIs.

## Observations (factual)

1. The script ran once and exited with code 0. The log records one access with matching holdout
   checksums. Its config hash equals the gate value. The config and the critic report were
   unchanged on disk after the run.
2. All seven holdout metrics are below the training OOF values at the same threshold. The gaps
   range from -0.0051 (ROC-AUC) to -0.0179 (recall). For five metrics, the OOF value lies inside
   the holdout 95% bootstrap CI. For balanced accuracy (OOF 0.8067 vs CI upper bound 0.8059) and F1
   (OOF 0.6911 vs upper bound 0.6910), it lies just above the CI. These CIs cover holdout sampling
   variation only, not OOF fold-to-fold variation. The lowest per-fold OOF F1 (0.674577) is below
   the holdout F1 (0.6763).
3. Ranking quality held up: holdout ROC-AUC is 0.9011 (CI 0.8944 – 0.9074), compared with OOF 0.9062.
4. At 0.35 the model predicts 2,651 positives (1,687 TP + 964 FP) for 2,338 actual positives.
   Recall (0.7216) is higher than precision (0.6364), the same direction as in OOF.
5. Subgroups, sex: Male has a much higher FPR than Female (0.183 vs 0.047) and higher recall
   (0.737 vs 0.630). The base rates also differ (0.306 vs 0.105). Female ROC-AUC (0.934) is higher
   than Male (0.874). Selection rate is close to the base rate for Female (0.109 vs 0.105) and above
   it for Male (0.352 vs 0.306).
6. Subgroups, race (groups with at least 100 rows): F1 ranges from 0.617 (Black) to 0.723
   (Asian-Pac-Islander), and FPR from 0.057 (Black) to 0.141 (White).
7. Subgroups, age: FPR is about 0.23 in every band from 45 upward (45-54: 0.233, 55-64: 0.231,
   65+: 0.230). It is 0.011 for 17-24. For 65+, the selection rate (0.333) is well above the base
   rate (0.195), and precision is 0.442. ROC-AUC falls with age, from 0.917 (17-24) to 0.841
   (45-54).
8. The holdout artifacts include no DummyClassifier holdout result. The baseline comparison
   comes from grouped CV on training data (Task A handoff).
9. Nothing was tuned, re-selected or re-thresholded after these results. Model, threshold, config
   and code are unchanged.

## Artifacts for the post-holdout audit

- `reports/phase4_holdout_evaluation.md`: human-readable holdout report
- `reports/phase4_holdout_metrics.json`: metrics, bootstrap CIs, confusion matrix, predictions SHA-256
- `reports/phase4_holdout_subgroups.csv`: sex, race and age-band results at 0.35, with a `small_group` flag
- `reports/phase4_holdout_predictions.csv`: saved predictions, SHA-256 `22ebdac0…e947f7`; all
  results recompute from it via `adult_income.holdout.report_from_saved_predictions()`
- `reports/phase4/holdout_access_log.json`: single access entry, checksums, config and source hashes
- `reports/phase4/holdout_evaluation.json`: skill stamp (`"skill": "model-evaluation"`), `accesses_logged: 1`
- `configs/phase4_final_model.json` (SHA-256 `35dc0461…e329a0`, unchanged) and
  `reports/phase4/model_selection.json` (OOF reference values)
- Script: `.claude/skills/model-evaluation/scripts/evaluate_holdout.py`; code: `src/adult_income/holdout.py`, `src/adult_income/evaluation.py`

Do not run `evaluate_holdout.py` again. It refuses a second access.
