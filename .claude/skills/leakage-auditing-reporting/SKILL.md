---
name: leakage-auditing-reporting
description: Independently audit the Adult Income workflow for data leakage and unreproducible results by inspecting the actual Python code, data checksums and reports - not other agents' summaries - then issue a go / fix-first / stop verdict with evidence. Use before any holdout evaluation and whenever results need independent verification.
---

# Leakage Auditing and Reporting

## Purpose

Give an independent, evidence-based verdict on whether the workflow is leak-free and its
reported results are genuine. Combine a mechanical audit script with manual code review.
Other agents' conclusions are claims to verify, never evidence.

## When to use

- After modeling, before the holdout is evaluated (gate 1).
- After the one-time holdout evaluation (gate 2: holdout untouched until then, metrics recompute).
- Whenever a result looks too good or code changes touch data handling or preprocessing.

## Required inputs

- Code: `src/adult_income/*.py`, `scripts/*.py`, `.claude/skills/*/scripts/*.py`, `tests/*.py`
- Data integrity record: `data/checksums.json`
- Reports to verify: `reports/phase2_*`, `configs/phase2_model_configs.json`, `reports/phase3/*.json`
- Claims to verify: the other agents' handoffs

## Steps

1. Run the mechanical audit from the project root (about a minute):
   `.venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py`
   It writes `reports/phase3/leakage_audit.json` and `leakage_audit.md` with checks for:
   checksums; read_split calls and holdout references in code; direct `.fit` calls;
   Pipeline/ColumnTransformer structure; excluded columns; fold-only fitting (spy step);
   shuffled-target control; independent recomputation of every reported CV metric.
   Holdout references in `tests/` are listed under `holdout_references_in_tests_for_disclosure`
   (not a failing check): review each one and confirm it only checks split integrity.
2. Manually review the code the script cannot judge:
   - `src/adult_income/features.py`: exclusions, imputation/encoding choices, `remainder="drop"`.
   - `src/adult_income/models.py` and `train.py`: CV setup, scoring, no fitting outside CV.
   - `src/adult_income/data.py`, `split.py`: only stateless cleaning before the split; grouping.
   - Every `direct_fit_calls_for_review` location: is it fit on a training fold / training split only?
3. Verify at least three specific numeric claims from the other agents' handoffs against the
   JSON outputs or CSVs. Record claim, source checked, and match / mismatch.
4. Classify each finding: **blocking** (leakage, wrong data, unreproducible or fabricated
   numbers), **non-blocking** (quality, documentation), or **observation**.
5. Issue a verdict: `go` (no blocking findings), `fix-first` (blocking findings with a fix),
   or `stop` (fundamental problem).

## Expected outputs

- `reports/phase3/leakage_audit.json` and `.md` (stamped `"skill": "leakage-auditing-reporting"`)
- A critic report with sections: Checks run, Code reviewed (file:line evidence), Claims verified,
  Findings (blocking / non-blocking / observations), Verdict.

## Validation checks

- Every finding cites a file and line, a JSON field, or a command output.
- The verdict follows from the findings (any blocking finding → not `go`).
- The holdout is never read: hashing for the checksum is the only access.

## Data leakage precautions (what to look for)

- Preprocessing or feature statistics fit on all data, before the split, or outside the Pipeline.
- EDA or feature decisions based on holdout data; any read of `holdout.csv` in analysis code.
- Target-derived features; excluded columns (`fnlwgt`, `sex`, `race`, `row_id`, `source`,
  `education`, `income`) reaching the model.
- Identical records shared between train and holdout (Phase 1 group split prevents this).
- Model selection, tuning or threshold choice using the holdout.
- Metrics in reports that do not recompute from saved outputs, or that change between runs.
- Do not modify project code or data while auditing; report findings for the supervisor to fix.

## Reuses

`adult_income` package (pipelines, data loading, checksums); Phase 2 reports.
