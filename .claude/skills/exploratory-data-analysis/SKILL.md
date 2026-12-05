---
name: exploratory-data-analysis
description: Run training-split-only exploratory analysis for Adult Income (target balance, missingness vs target, numeric and categorical distributions, Spearman correlations, sensitive-attribute context) and extract findings that inform feature and preprocessing decisions. Use after data profiling and before feature engineering.
---

# Exploratory Data Analysis (training split only)

## Purpose

Produce evidence-based findings about the training data that downstream agents need:
class imbalance, whether missingness is informative, skewed or top-coded numeric features,
rare categories, redundant columns, correlations with the target, and sensitive-attribute
patterns relevant to fairness.

## When to use

- After `data-profiling-cleaning` has passed.
- Before deciding features, imputation, encoding or the evaluation metric.
- When asked to explain *why* a preprocessing choice was made.

## Required inputs

- `data/splits/train.csv` (verified by the profiling skill)
- Existing EDA code: `src/adult_income/eda.py`

## Steps

1. Run from the project root:
   `.venv/Scripts/python.exe .claude/skills/exploratory-data-analysis/scripts/run_training_eda.py`
   This regenerates `reports/phase2_eda.md` and the five figures in `reports/figures/`, then
   writes `reports/phase4/eda_findings.json`.
2. Check `outputs_identical_to_previous` in the JSON. All `true` means the EDA is
   reproducible; any `false` must be explained (code or data changed).
3. Read `findings` and `reports/phase2_eda.md`. Extract, with exact numbers:
   - positive rate (imbalance → do not select models by accuracy);
   - missingness vs target for `workclass` / `occupation` / `native-country`;
   - zero share and top-coding of `capital-gain` / `capital-loss`;
   - strongest Spearman correlations with the target, and `fnlwgt`'s correlation;
   - whether `education` maps one-to-one onto `education-num`;
   - categories with fewer than 10 rows;
   - positive rate by sex (fairness context only).
4. Turn each finding into an implication for preprocessing or evaluation, and label it as a
   recommendation (the feature engineer decides).

## Expected outputs

- `reports/phase4/eda_findings.json` (stamped `"skill": "exploratory-data-analysis"`)
- Regenerated `reports/phase2_eda.md` and `reports/figures/fig1..fig5*.png` (byte-identical
  if nothing changed)
- A written list of findings → implications.

## Validation checks

- Every number quoted in your summary appears in `eda_findings.json` or `phase2_eda.md`.
- The EDA report states that the holdout was not read.
- Regenerated outputs are identical to the previous ones (or the difference is explained).

## Data leakage precautions

- EDA uses the **training split only**. Looking at holdout distributions — even just
  category frequencies — would let holdout information influence feature decisions.
- EDA findings may guide *which* transformations to use, but the transformations' parameters
  (imputation values, scaling statistics, category lists) must be learned inside the Pipeline
  on training folds, never from these EDA statistics.
- `sex` and `race` are analyzed for fairness context only; they are not model features (D3).

## Reuses

`adult_income.eda` (figures and report), `adult_income.features` (feature lists).
