---
name: data-profiling-cleaning
description: Re-run Adult Income dataset acquisition and preparation checks (fresh UCI download vs recorded checksums, regenerated training partition identical to the saved split), then profile the training split and verify that only stateless cleaning was applied before the split (labels, "?" sentinels, whitespace, dtypes, duplicates, checksums). Use before any EDA, feature work or modeling, and whenever data quality or integrity needs to be confirmed.
---

# Data Profiling and Cleaning

## Purpose

Confirm the training data is exactly what Phase 1 produced and is fit for analysis:
correct schema and dtypes, binary labels, `?` converted to missing, no untrimmed strings,
known duplicate structure, and unchanged checksums. This skill **verifies** cleaning; it
does not re-clean or modify data.

## When to use

- At the start of any workflow run, before EDA or modeling.
- After anything that might have touched `data/` (to confirm files are unchanged).
- When a downstream agent reports surprising values (e.g. unexpected labels or categories).

## Required inputs

- `data/splits/train.csv` (created by `python scripts/prepare_data.py`)
- `data/checksums.json` (recorded SHA-256 of raw files and splits)

## Steps

0. Acquisition and preparation (writes nothing in `data/`):
   `.venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/verify_acquisition.py`
   In `reports/phase4/data_acquisition.json` confirm `all_checks_passed` is `true`: the fresh UCI
   download matches the recorded checksums, and the regenerated training partition is byte-identical
   to `data/splits/train.csv`. Partition row ids are disjoint and no duplicate group crosses
   train/holdout. A failed download is reported in `download.error`; do not hide it.
1. Run the profiling script from the project root:
   `.venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/profile_training_split.py`
   (macOS/Linux: `.venv/bin/python`). It aborts if `train.csv` does not match its checksum.
2. Open `reports/phase4/data_profile.json` and confirm `all_checks_passed` is `true`.
3. Read `missing_by_column`: missing values are expected only in `workclass`, `occupation`
   and `native-country`. Any other column with missing values is a finding.
4. Read `duplicates_within_train`: duplicates are kept by design (D8); report the counts,
   do not delete rows.
5. Read `checksums_match`: every entry must be `true`. A `false` means data was modified;
   stop and report it.
6. Summarize the profile (rows, target balance, missingness, duplicates, check results) for
   the next agent, quoting numbers exactly as written in the JSON.

## Expected outputs

- `reports/phase4/data_acquisition.json` and `reports/phase4/data_profile.json` (stamped `"skill": "data-profiling-cleaning"`)
- A short written summary of the profile and any failed check.

## Validation checks

- `cleaning_checks`: expected columns, unique `row_id`, binary labels, no `?`, no untrimmed
  strings, no trailing-period labels, integer numeric columns, no missing target.
- Target positive rate is about 24% (`positive_rate`); a large deviation means the wrong file.
- Checksums of raw data and both splits match `data/checksums.json`.

## Data leakage precautions

- Read **only** `data/splits/train.csv`. Never open, parse or summarize `holdout.csv`; the
  holdout is only hashed by the checksum check.
- Only stateless cleaning is allowed before the split (parsing, trimming, `?` → missing,
  label normalization, dtype casting). Do **not** impute, scale, encode, drop outliers or
  compute any statistic that is later used to transform data here — that belongs inside
  the model Pipeline.
- Never modify or overwrite files in `data/raw/` or `data/splits/`.

## Reuses

`adult_income.data` (`read_split`, column definitions), `adult_income.split.duplicate_summary`,
`adult_income.skill_tools` (checksums, result writing).
