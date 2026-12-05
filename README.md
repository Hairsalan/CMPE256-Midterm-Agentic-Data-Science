# Multi-Agent Data Science System — UCI Adult Income

CMPE 256 project. An end-to-end, multi-agent data science system built with Claude Code
subagents and reusable `SKILL.md` files. It predicts whether an individual's annual income
exceeds $50K using the [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) dataset.

A supervisor coordinates specialized agents (data engineering, EDA, feature engineering,
model training, evaluation). An independent critic agent audits the actual implementation
for data leakage and reproducibility before and after the holdout test set is used.

> **Status:** Phase 0 (project setup). The dataset and ML workflow are not implemented yet.
> See [`docs/plan.md`](docs/plan.md) for the architecture and phased plan.

## Setup

Requires Python 3.12.

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

```bash
# Git Bash / macOS / Linux
python -m venv .venv
source .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Project layout

```
.claude/agents/     Claude Code subagent definitions
.claude/skills/     Project-level skills (SKILL.md + scripts)
data/raw/           Downloaded dataset (not committed)
data/splits/        Train / holdout splits (not committed)
docs/               Architecture plan and decisions
notebooks/          Exploratory notebooks
reports/            Final report and figures
runs/               Per-run artifacts and agent traces (not committed)
src/adult_income/   Python package with the ML pipeline code
tests/              pytest test suite
```

## Key machine learning guarantees

- scikit-learn `Pipeline` + `ColumnTransformer`; all learned preprocessing is fit on training data only
- Stratified train/holdout split; the holdout test set is used exactly once
- `DummyClassifier` baseline and multiple evaluation metrics
- Fixed random seeds; results are reproducible

## References

See [`docs/plan.md`](docs/plan.md) for the reference repositories reviewed and how they were used.
