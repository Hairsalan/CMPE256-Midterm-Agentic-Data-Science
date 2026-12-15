# Multi-Agent Data Science System — UCI Adult Income

**▶ Video walkthrough: <https://youtu.be/zhOLjo3aTp0>**

CMPE 256 project. An end-to-end, multi-agent data science system built with Claude Code
subagents and reusable `SKILL.md` files. It predicts whether an individual's annual income
exceeds $50K using the [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) dataset
(48,842 records, 23.93% above $50K).

> **Status:** Complete. Five agents using seven skills ran the full workflow, from data
> acquisition to an audited one-time holdout evaluation. See
> [`reports/phase4_agentic_execution.md`](reports/phase4_agentic_execution.md) for the agent run,
> [`reports/phase4_holdout_evaluation.md`](reports/phase4_holdout_evaluation.md) for the final
> results and [`reports/phase4_leakage_audit.md`](reports/phase4_leakage_audit.md) for both audits.

## How it works

A Supervisor (the main Claude Code session) runs four specialized agents in order and passes
each agent's written handoff to the next. Each agent has its skills preloaded through the
`skills:` field of its definition and runs the skills' scripts. The agents check and decide;
plain Python scripts do the calculations, so every number comes from an executed run.

| Step | Agent | Skills | Handoff |
|---|---|---|---|
| 1 | Data Analyst | `data-profiling-cleaning`, `exploratory-data-analysis` | [`01_data_analyst.md`](reports/phase4/01_data_analyst.md) |
| 2 | Feature Engineer | `feature-engineering`, `model-preprocessing` | [`02_feature_engineer.md`](reports/phase4/02_feature_engineer.md) |
| 3 | Modeling Agent | `model-training`, `model-evaluation` | [`03_modeling_agent.md`](reports/phase4/03_modeling_agent.md) |
| 4 | Critic (read-only) | `leakage-auditing-reporting` | [`04_critic_pre_holdout.md`](reports/phase4/04_critic_pre_holdout.md): **GO** (23/23 checks) |
| 5 | Modeling Agent, authorized once | `model-evaluation` | [`05_modeling_agent_holdout.md`](reports/phase4/05_modeling_agent_holdout.md) |
| 6 | Critic (read-only) | `leakage-auditing-reporting` | [`06_critic_post_holdout.md`](reports/phase4/06_critic_post_holdout.md): **GO** (37/37 checks) |

The Critic has no Write or Edit tools and audits the actual code, data checksums and saved
predictions rather than the other agents' summaries. The holdout evaluation code refuses to run
unless the Critic's saved verdict is `GO` and no earlier holdout access has been logged.

Agent definitions are in [`.claude/agents/`](.claude/agents/) and skills in
[`.claude/skills/`](.claude/skills/). Evidence extracted from the agent transcripts (preloaded
skills, commands run, files written) is in
[`reports/phase4/agent_execution_evidence.json`](reports/phase4/agent_execution_evidence.json).

## Results

Grouped stratified 5-fold cross-validation on the training split (39,073 rows), mean ± std,
threshold 0.5 ([`reports/phase4_model_comparison.md`](reports/phase4_model_comparison.md)):

| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.7607 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.2393 ± 0.0000 |
| LogisticRegression | 0.8526 ± 0.0045 | 0.7659 ± 0.0073 | 0.7355 ± 0.0126 | 0.5996 ± 0.0143 | 0.6606 ± 0.0113 | 0.9063 ± 0.0044 | 0.7667 ± 0.0102 |
| RandomForestClassifier | 0.8506 ± 0.0047 | 0.7744 ± 0.0079 | 0.7129 ± 0.0096 | 0.6284 ± 0.0142 | 0.6680 ± 0.0119 | 0.8958 ± 0.0048 | 0.7531 ± 0.0132 |

LogisticRegression was selected by ROC-AUC, confirmed by average precision. RandomForest was
overfitting (train ROC-AUC 0.9968 vs validation 0.8958). The decision threshold, 0.35, was chosen
by F1 on out-of-fold training predictions, before the holdout was opened.

Final evaluation on the untouched holdout (9,769 rows, evaluated once, 95% bootstrap CIs;
[`reports/phase4_holdout_evaluation.md`](reports/phase4_holdout_evaluation.md)):

| Metric | LogisticRegression | 95% CI | DummyClassifier |
|---|---:|---:|---:|
| Accuracy | 0.8347 | 0.8273 – 0.8421 | 0.7607 |
| Balanced accuracy | 0.7959 | 0.7856 – 0.8059 | 0.5000 |
| Precision | 0.6364 | 0.6172 – 0.6555 | 0.0000 |
| Recall | 0.7216 | 0.7026 – 0.7398 | 0.0000 |
| F1 | 0.6763 | 0.6608 – 0.6910 | 0.0000 |
| ROC-AUC | 0.9011 | 0.8944 – 0.9074 | 0.5000 |
| Average precision | 0.7543 | 0.7377 – 0.7701 | 0.2393 |

Confusion matrix: TN 6,467, FP 964, FN 651, TP 1,687. `sex` and `race` are not model features
but are used for subgroup analysis: the false-positive rate is 0.183 for men and 0.047 for
women, so the model is not equally fair across groups.

## Safeguards against reward hacking

- Split first: an 80/20 stratified train/holdout split with duplicate records grouped into the
  same partition. Only stateless cleaning happens before the split.
- All learned preprocessing (imputation, scaling, one-hot encoding, rare-category grouping)
  sits inside a scikit-learn `Pipeline` + `ColumnTransformer` and is refit in every training fold.
- `StratifiedGroupKFold` cross-validation so identical records never cross folds.
- EDA, model selection and threshold selection use the training split only.
- `DummyClassifier` baseline and seven metrics, with CV mean ± std and holdout confidence intervals.
- No target leakage: `education` dropped in favour of `education-num`; `fnlwgt`, `sex` and
  `race` excluded from the features.
- The holdout was evaluated exactly once, after the Critic's GO, and the access is logged
  with the file's SHA-256 in [`reports/phase4/holdout_access_log.json`](reports/phase4/holdout_access_log.json).
- Fixed random seed (42), recorded dataset checksums and a frozen model config
  ([`configs/phase4_final_model.json`](configs/phase4_final_model.json)).

## Setup and reproduction

Requires Python 3.12.

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_data.py   # downloads UCI Adult, writes the splits, records checksums
pytest
```

```bash
# Git Bash / macOS / Linux
python -m venv .venv
source .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_data.py
pytest
```

- `python scripts/run_phase4.py` re-runs the training-side workflow (grouped CV, model selection,
  threshold) without an LLM. It rewrites the Phase 4 training reports.
- `claude --agent supervisor` starts the multi-agent workflow in Claude Code.
- The holdout evaluation is already recorded, so `evaluate_holdout.py` refuses to run again.

## Project layout

```
.claude/agents/     Claude Code subagent definitions (supervisor + 4 agents)
.claude/skills/     Seven reusable skills (SKILL.md + scripts)
configs/            Frozen model configuration
data/raw/           Downloaded dataset (not committed)
data/splits/        Train / holdout splits (not committed)
docs/               Architecture plan and decision log
reports/            Phase reports, figures, predictions, agent handoffs and audits
runs/               Per-run artifacts (not committed)
scripts/            Entry points for data preparation and reproduction
src/adult_income/   Python package with the ML pipeline code
tests/              pytest test suite
```

## References

See [`docs/plan.md`](docs/plan.md) for the architecture, the decision log and the reference
repositories reviewed and how they were used.
