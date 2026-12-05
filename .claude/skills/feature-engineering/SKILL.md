---
name: feature-engineering
description: Decide and audit the Adult Income model feature set - which columns are features, which are excluded and why, redundant columns, single-feature target-leakage screening, and proxy measurement for excluded sensitive attributes (sex, race). Use after EDA and before building or changing the preprocessing pipeline.
---

# Feature Engineering and Feature-Set Audit

## Purpose

Make the feature set explicit and defensible: every column is either a model feature or
excluded with a documented reason, no feature leaks the target, redundant columns are
removed, and proxies for excluded sensitive attributes are measured and reported.

## When to use

- After `exploratory-data-analysis`, when turning findings into feature decisions.
- Before adding, removing or transforming any feature.
- When a reviewer asks whether excluding `sex`/`race` actually removes their information.

## Required inputs

- EDA findings (`reports/phase4/eda_findings.json` or the data analyst's handoff)
- Feature definitions: `src/adult_income/features.py`
  (`NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `EXCLUDED_COLUMNS`)
- `data/splits/train.csv`

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/feature-engineering/scripts/audit_feature_set.py`
2. In `reports/phase4/feature_audit.json` check `structure_checks`: all features present,
   features and exclusions disjoint, every column accounted for, `education` redundant.
3. Check `leakage_screen.suspicious_features`. Any feature whose single-feature CV ROC-AUC
   is ≥ 0.95 must be investigated as possible target leakage before it is used.
4. Review `proxy_cramers_v` for `sex` and `race`, and the `Husband`/`Wife` × `sex` crosstab.
   Report the strongest proxy; it must be examined in the fairness analysis.
5. Write the feature decisions: final feature list, each exclusion with its reason
   (decision ID from `docs/plan.md`), and any proposed new transformation with evidence.
   Do not change `features.py` unless the supervisor approves a change.

## Expected outputs

- `reports/phase4/feature_audit.json` (stamped `"skill": "feature-engineering"`)
- A feature-decision summary: features, exclusions with reasons, leakage screen result,
  proxy findings, recommendations.

## Validation checks

- `every_column_accounted_for` is `true` and `unaccounted_columns` is empty.
- No excluded column (`income`, `fnlwgt`, `sex`, `race`, `row_id`, `source`, `education`)
  is in the feature lists.
- `suspicious_features` is empty, or each entry is explained.

## Data leakage precautions

- Never create features from the target (e.g. target means per category computed on the
  whole training set). If target encoding is ever needed, it must run inside the Pipeline with
  internal cross-fitting (e.g. `sklearn.preprocessing.TargetEncoder`).
- Feature statistics used by the model (category lists, bins, scaling) must be learned inside
  the Pipeline on training folds, not computed here and hard-coded.
- The single-feature screen fits its own small pipeline inside cross-validation, so it does
  not leak either. Use the training split only; never the holdout.
- Provenance columns (`row_id`, `source`) must never be features.

## Reuses

`adult_income.features` (feature lists, `build_preprocessor`), `adult_income.models.make_grouped_cv` (grouped single-feature CV).
