# CLAUDE.md

Guidance for Claude Code (main session and all subagents) working in this repository.

## Assignment

Build an **end-to-end multi-agent data science system** using reusable `SKILL.md` files,
applied to the **UCI Adult Income** dataset (binary target: income `>50K` vs `<=50K`).

Hard requirements:

- It must be a **functioning** multi-agent system, not a collection of markdown files.
  Agents must actually perform their assigned work, and skills must actually be used during execution.
- The system must run **end-to-end** on the Adult dataset.
- Mandatory: scikit-learn `Pipeline`, `ColumnTransformer`, stratified splitting, a
  `DummyClassifier` baseline, multiple evaluation metrics, and an **untouched holdout test set**.
- An **independent critic** must audit the actual implementation (code and artifacts), not summaries.
- All results must be **genuine and reproducible**. Never invent, round up, or estimate a metric:
  every reported number must come from an executed run and be traceable to an artifact.

The full architecture and phased plan is in `docs/plan.md`. Follow it; record any change of
decision there.

## Machine learning rules (non-negotiable)

1. **Split first.** The only operations allowed before the train/holdout split are stateless:
   parsing, whitespace stripping, `?` → NaN, label normalization and dtype casting. Nothing may be
   *learned* from the data before the split. Duplicate records are kept, not deleted; identical
   records are grouped so they always land in the same partition.
2. **All learned preprocessing goes inside the `Pipeline`.** Imputation, scaling, encoding,
   rare-category grouping, feature selection, and resampling are fit only on training folds.
   Never call `fit` or `fit_transform` on the full dataset or the holdout.
3. **Stratify.** The holdout split uses `stratify=y`; cross-validation uses `StratifiedKFold`.
4. **EDA uses the training split only.** Feature decisions must not be informed by holdout data.
5. **The holdout is used exactly once**, for final evaluation of the already-selected model,
   and only after the critic's pre-holdout audit passes. No tuning, model selection, or threshold
   selection on the holdout. Thresholds come from out-of-fold training predictions.
6. **Always compare to the `DummyClassifier` baseline.**
7. **Report multiple metrics:** ROC-AUC, PR-AUC, F1, precision, recall, balanced accuracy,
   accuracy (plus confusion matrix). Report CV mean ± std, and holdout confidence intervals.
8. **Reproducibility:** use `adult_income.RANDOM_SEED` (42) everywhere randomness exists; record
   dataset checksums; persist configs and decisions so a run can be re-executed without an LLM.
9. **No target leakage:** no feature may be derived from the target. `education` and
   `education-num` encode the same information; keep only one.
10. **Excluded from model features:** `fnlwgt` (census sampling weight), `sex` and `race`
    (kept only for fairness analysis), and the provenance columns `source` and `row_id`.
    `age` is a feature and is also used for age-band subgroup analysis.

## Conventions

- Python 3.12, virtual environment in `.venv/`, dependencies pinned in `requirements.txt`.
- Pipeline code lives in `src/adult_income/`; tests live in `tests/` and run with `pytest`.
- Raw data goes in `data/raw/`, splits in `data/splits/`, run artifacts in `runs/`; none are committed.
- Keep things simple: do not add agent frameworks, API integrations, or dependencies that
  are not needed.
- Code adapted from reference repositories must keep attribution (see `docs/plan.md`).
  Do not copy from repositories without a license (Emily2040, DS-Agent); re-author ideas instead.
