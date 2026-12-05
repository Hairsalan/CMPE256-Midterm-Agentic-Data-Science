# Project Plan: Multi-Agent Data Science System for UCI Adult Income

Approved architecture and decisions. Created in Phase 0 (2026-12-04). Record any change of
decision in the Decision Log at the bottom.

---

## 1. Reference repository review

All nine instructor reference repositories were shallow-cloned and inspected (READMEs, licenses,
agent code, `SKILL.md` files). Nothing from them was executed.

| Repo | License | What it contains | Use in this project |
|---|---|---|---|
| [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills) | MIT | 177 skills. The `scikit-learn` skill covers Pipeline, ColumnTransformer, StratifiedKFold and leakage warnings, with a 290-line classification script. No `DummyClassifier`. | **High.** Primary basis for modelling skills (adapt with attribution). |
| [Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills) | **None found** | 25 skills with an 8-section decision contract: `leakage-adversary`, `baseline-ablation-lab`, `evaluation-reality-check`, `experiment-provenance-ledger`. Leakage probe is shallow (key overlap + column-name heuristics). | **High as a design reference only.** No license, so re-author, do not copy. |
| [K-Dense-AI/agentic-data-scientist](https://github.com/K-Dense-AI/agentic-data-scientist) | MIT | Google ADK + Claude Agent SDK. Plan → review → implement → review → criteria-check. Read-only, evidence-based reviewer prompt. Loads skills into `.claude/skills/`. | **High for patterns** (critic design, success criteria). Not used as a dependency. |
| [ericwang915/data-scientist-skills](https://github.com/ericwang915/data-scientist-skills) | MIT | 79 short checklist skills (~60 lines, no scripts). | **Medium.** Starting text for classification, evaluation, tuning and report skills. |
| [wenmin-wu/ds-skills](https://github.com/wenmin-wu/ds-skills) | MIT (README) | 535 Kaggle-distilled technique cards (e.g. `inner-kfold-target-encoding`, `adversarial-validation`). | **Medium.** Technique snippets. |
| [Votee-AI/magic-agent-skills](https://github.com/Votee-AI/magic-agent-skills) | Apache-2.0 + NOTICE | Data skills with real scripts (`infer_schema.py`, `check_constraints.py`); lifecycle checkpoint and decision-log patterns. No train/test awareness. | **Medium.** Data-validation ideas; keep NOTICE if code is adapted. |
| [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team) | MIT | LangGraph + OpenAI. LLM-routed supervisor over 12 agents. Its Data Cleaning Agent imputes and removes outliers on the full dataset before any split. | **Medium.** Supervisor pattern, and an example of leakage to avoid. |
| [zjunlp/DataMind](https://github.com/zjunlp/DataMind) | README badge Apache-2.0; no LICENSE file found | Research code for 5 papers; skills are benchmark-specific. `docs/project-level-skills-guide.md` covers verifying skill usage. | **Low.** |
| [guosyjlu/DS-Agent](https://github.com/guosyjlu/DS-Agent) | **None found** | ICML 2024 research code (GPT-3.5/4, MLAgentBench, case-based retrieval). | **Low.** Idea only. |

## 2. Skills to build (adapted where possible)

| Project skill | Source | Notes |
|---|---|---|
| `adult-data-ingestion` | New | Download, checksum, stateless cleaning |
| `data-contract-validation` | Votee `magic-data-validation` (Apache-2.0) | Schema and constraint checks |
| `stratified-holdout-split` | New | One-time split, holdout hashing and access guard |
| `train-only-eda` | New | EDA on the training split only |
| `sklearn-preprocessing-pipeline` | K-Dense `scikit-learn` (MIT) | Adult-specific ColumnTransformer |
| `baseline-model-selection` | K-Dense `scikit-learn` + ericwang `classification`/`model-evaluation` (MIT) | Adds `DummyClassifier` |
| `hyperparameter-search` | ericwang `hyperparameter-tuning` (MIT) | Inside CV on training data only |
| `holdout-evaluation` | Re-authored, inspired by Emily2040 `evaluation-reality-check` | Single access, CIs, calibration, slices |
| `leakage-audit` | Re-authored, inspired by Emily2040 `leakage-adversary` | Static + dynamic checks |
| `reproducibility-audit` | Re-authored, inspired by Emily2040 `experiment-provenance-ledger` | Checksums, re-execution |
| `report-writing` | ericwang `write-report` (MIT) | Final report |
| `run-pipeline` | New | Supervisor playbook |

All adapted material gets attribution here and license copies under `third_party/LICENSES/`.

## 3. Architecture

**Principle:** agents make and record decisions, deterministic Python performs the computation,
and an independent critic verifies both.

```
                run-pipeline skill (SUPERVISOR = main Claude Code thread)
                reads stage manifests, gates progression, routes fixes (max 2 retries)
  ┌────────────┬─────────────┬──────────────┬──────────────┬────────────┐
  ▼            ▼             ▼              ▼              ▼            ▼
data-engineer eda-analyst  feature-eng.  model-trainer   evaluator   leakage-critic
ingest,       TRAIN split  ColumnTrans-  Dummy + LR +    holdout     read-only,
validate,     only →       former spec   HGB + RF,       ONCE, after independent;
stratified    feature_                   stratified      critic      gate 1 (pre-holdout)
split, hash   spec                       5-fold CV       gate 1      gate 2 (post-holdout)
```

- **Workers** preload their skills via the subagent `skills:` frontmatter field, run the skill's
  bundled scripts, and persist decisions (feature spec, model candidates, threshold policy) to
  config artifacts.
- **Handoffs:** each stage writes `runs/<run_id>/<NN_stage>/manifest.json` (input/output
  SHA-256, skill name, status, decisions) and `report.md`. The supervisor only advances when the
  manifest has `status: ok`.
- **Critic independence:** separate context; sees code and artifacts only, not worker reasoning;
  no Write/Edit tools; runs only its own audit scripts; may use a different model than workers;
  a `PreToolUse` hook blocks workers from editing the audit skill. Verdict: `go` | `fix-first` | `stop`.
- **Critic gate 1 (pre-holdout):** static scan for `fit`/`fit_transform` outside a Pipeline or before
  the split; load saved estimator and assert `Pipeline` with a `ColumnTransformer`; zero train/holdout
  row-hash overlap; Dummy baseline exists; re-run CV from saved config and match metrics;
  shuffled-target sanity check falls to chance.
- **Critic gate 2 (post-holdout):** holdout hash unchanged; access log shows exactly one access;
  metrics recompute from saved predictions.
- **Critic validation:** planted-leak fixtures (scaler before split, imputer on full data,
  target-derived feature, selection on all data, threshold tuned on holdout) must each yield `stop`;
  the clean pipeline must yield `go`.

### Claude Code integration (verified against current docs)

- Subagents: `.claude/agents/<name>.md` (frontmatter: `name`, `description`, `tools`,
  `disallowedTools`, `model`, `skills`, `hooks`, `maxTurns`; body = system prompt).
- Skills: `.claude/skills/<name>/SKILL.md` with bundled `scripts/` and references;
  `${CLAUDE_SKILL_DIR}` resolves to the skill folder.
- `skills:` in a subagent injects the full skill content at startup.
- Headless run: `claude -p "/run-pipeline" --output-format stream-json --verbose`, with the trace
  saved to `runs/<id>/agent_trace.jsonl` (subagent messages carry `parent_tool_use_id`).
- `SubagentStart` / `SubagentStop` hooks append to an activity log.
- **Skill-usage evidence:** preloaded skills + `Skill`/`Bash` tool calls in the trace + skill
  name/version stamped into each stage manifest by the skill scripts.

## 4. Technology stack

- Python 3.12, `venv`, `requirements.txt` with pinned versions.
- Phase 0 dependencies: pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter, pytest.
- Add a dependency only when a phase genuinely needs it (e.g. a YAML parser for configs).
- No agent frameworks (LangGraph, ADK), no external LLM API integrations, no MLflow/H2O.
  Claude Code is the agent runtime; a JSON manifest per stage is the run ledger.
- A single Python CLI (`python -m adult_income.cli <stage>|reproduce`) instead of `make`.

## 5. Leakage-free ML workflow

1. **Ingest** `adult.data` and `adult.test`; record SHA-256. To verify in Phase 1: 32,561 +
   16,281 = 48,842 rows, junk first line in `adult.test`, test labels ending in `.`, `?` sentinels
   in `workclass`, `occupation`, `native-country`.
2. **Stateless cleaning only** before split: strip whitespace, `?` → NaN, normalize labels, dtypes.
3. **Duplicates** are measured and documented but not deleted (D8).
4. **Stratified 80/20 split once** (seed 42) using a stratified *group* split so identical records
   stay in one partition; holdout stored separately and hashed (later phases read it only via a
   logging guard).
5. **EDA on the training split only.**
6. **Inside the Pipeline:** imputation, scaling, one-hot encoding (rare categories grouped at fit
   time), `log1p` on capital gain/loss. Drop `education` (redundant with `education-num`).
   Not model features: `fnlwgt` (D2), `sex` and `race` (D3), `source` and `row_id` (D9).
   Primary model features: `age`, `workclass`, `education-num`, `marital-status`, `occupation`,
   `relationship`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country`.
7. **Model selection:** stratified 5-fold CV on training data for `DummyClassifier`
   (most_frequent, prior), LogisticRegression, HistGradientBoosting, RandomForest; tuning with
   RandomizedSearchCV inside CV; selection by ROC-AUC; threshold from out-of-fold predictions.
8. **Final evaluation once** after critic gate 1: refit on the full training split; on the holdout
   report ROC-AUC, PR-AUC, F1, precision, recall, balanced accuracy, accuracy, log-loss, Brier,
   bootstrap 95% CIs, confusion matrix, calibration curve, and fairness/subgroup metrics by sex,
   race and age band (sex and race are used for this analysis only, not as features).
9. **Reproduce** from saved configs without an LLM; metrics must match exactly.

## 6. Directory structure

```
CMPE256_Midterm/
├── README.md  CLAUDE.md  requirements.txt  pytest.ini  .gitignore
├── .claude/
│   ├── agents/          data-engineer, eda-analyst, feature-engineer,
│   │                    model-trainer, evaluator, leakage-critic   (Phase 5)
│   └── skills/          one folder per skill in section 2           (Phase 4)
├── src/adult_income/    data/, features/, models/, evaluation/, audit/, provenance/, cli.py
├── data/raw/            downloaded dataset (not committed)
├── data/splits/         train / holdout (not committed)
├── docs/plan.md         this file
├── notebooks/           exploratory notebooks
├── reports/figures/     final report and figures
├── runs/<run_id>/       stage manifests, reports, agent traces (not committed)
├── tests/               unit tests, planted-leak fixtures, reproducibility test
└── third_party/LICENSES/  (added when adapted material is first included)
```

## 7. Phases and completion criteria

| Phase | Work | Done when |
|---|---|---|
| **0. Scaffold** | Directories, venv, pinned requirements, .gitignore, README, CLAUDE.md, this plan | venv works; `pytest` passes |
| **1. Data layer** | Ingest + checksums, schema checks, stateless cleaning, duplicate policy, stratified split, holdout guard | Row/missing counts verified and recorded; train vs holdout class ratio within 0.5 pp; tests show zero shared row hashes |
| **2. Modelling core** | ColumnTransformer pipeline, Dummy + 3 models, stratified CV, tuning, OOF threshold | CV table (mean ± std); every model beats Dummy; spy-transformer test proves fitting sees training folds only |
| **3. Evaluation + audit code** | Holdout evaluator (single access), bootstrap CIs, calibration, slices; audit checks; planted-leak fixtures | Critic flags all planted leaks `stop` and the clean pipeline `go` |
| **4. Skills** | SKILL.md files with attribution; script wrappers; references | Each SKILL.md under 500 lines; scripts run; manifests carry skill stamps |
| **5. Agents + supervisor** | Six subagents, `run-pipeline` skill, hooks, handoff contracts, critic gates, retry loop | Interactive `/run-pipeline` completes; trace shows every subagent and skill script executed |
| **6. End-to-end + reproducibility** | Headless run with trace; LLM-free `reproduce` | Two full runs; `reproduce` matches metrics exactly; critic gate 2 returns `go` |
| **7. Report + packaging** | Final report, README, attribution | Fresh clone following README reproduces results |

## 8. Decision log

| # | Decision | Status |
|---|---|---|
| D1 | Holdout: combine the official `adult.data` and `adult.test` files, then create our own stratified 80/20 train/holdout split with `random_state=42`. | **Confirmed** (2026-12-04) |
| D2 | `fnlwgt` (census sampling weight) is excluded from the primary model's features. It stays in the dataset; an ablation may report its effect. | **Confirmed** (2026-12-04) |
| D3 | `sex` and `race` stay in the dataset for fairness analysis but are **excluded from the primary model's predictive features**. `age` remains a model feature and is also used for age-band subgroup analysis. | **Confirmed, modified** (2026-12-04) |
| D4 | Emily2040 and DS-Agent have no license: re-author ideas with citation, never copy. | Adopted |
| D5 | Supervisor is the main Claude Code thread driven by the `run-pipeline` skill (not a nested subagent). | Adopted |
| D6 | Phase 0 uses `requirements.txt` + `venv` only (no pyproject, no uv) to keep setup simple. | Adopted |
| D7 | Random seed 42 everywhere (`adult_income.RANDOM_SEED`). | Adopted |
| D8 | Duplicates are **not deleted**. Records with identical attribute values (all 14 attributes, target excluded) form a group, and a stratified group split assigns each whole group to one partition, so identical records cannot cross train/holdout. | Adopted in Phase 1 (2026-12-04) |
| D9 | `source` (`train`/`test`, the official file a row came from) and `row_id` are kept as provenance columns only, never as features. | Adopted in Phase 1 (2026-12-04) |
| D10 | Missing categorical values are imputed as an explicit `Missing` category (not the most frequent value): on the training split, rows with missing `workclass` earn >50K at 9.6% vs 24.8% otherwise. Rare categories (< 10 rows in the fitting data) are grouped by the encoder. | Adopted in Phase 2 (2026-12-04) |
| D11 | Phase 2 compares DummyClassifier, LogisticRegression and RandomForest with **default hyperparameters** and a 0.5 threshold. Hyperparameter tuning (inside CV) and threshold selection (from out-of-fold training predictions) are deferred to a later phase. Selection metric: mean CV ROC-AUC, checked against average precision. | Adopted in Phase 2 (2026-12-04) |
| D12 | Cross-validation stays **ungrouped** `StratifiedKFold(5, shuffle=True, random_state=42)` for the Phase 2/3 model comparison. Measured on the training split: 75 duplicate groups cross a train/validation boundary (summed over 5 folds); ungrouped CV is optimistic versus grouped CV (`StratifiedGroupKFold` on the D8 duplicate groups) by 0.0001 mean ROC-AUC for LogisticRegression (0.906333 vs 0.906266) and 0.0009 for RandomForest (0.896751 vs 0.895805), below one fold std, ranking unchanged. **Before any tuning or out-of-fold threshold selection, CV switches to `StratifiedGroupKFold` with the D8 groups.** Critic agreed (Phase 3 review). | Adopted in Phase 3 (2026-12-04) |
| D13 | Phases were re-sequenced by the user: Phase 3 = skills + agents (plan §7 rows 4–5), holdout evaluation follows. Five agents, not six: `supervisor` (main session, `claude --agent supervisor`; supersedes the `run-pipeline` skill in D5), `data-analyst`, `feature-engineer`, `modeling-agent`, `critic` (read-only). Each specialist preloads its skills via the `skills:` frontmatter field; handoffs are files in `reports/phase3/`. | Adopted in Phase 3 (2026-12-04) |
| D14 | Entry criteria for the one-time holdout evaluation (from the Phase 3 critic review): (a) add balanced accuracy (CV mean ± std) and the confusion matrix to the evaluation code (CLAUDE.md rule 7); (b) choose the decision threshold from out-of-fold training predictions under grouped CV (D12, rule 5); (c) critic re-audit returns `go`. | Adopted in Phase 3 (2026-12-04) |
| D15 | Final CV is **`StratifiedGroupKFold(5, shuffle=True, random_state=42)`** with the D8 duplicate groups (14 original attributes; target and provenance excluded; identical records with conflicting labels share a group; group ids are never features). A grouped splitter without groups raises an error (no silent ungrouped fallback). The Phase 2/3 ungrouped results remain as history; D12's "before tuning or threshold selection" condition is met here. | Adopted in Phase 4 (2026-12-04) |
| D16 | Final evaluation uses seven metrics (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision) plus the confusion matrix. Model selection keeps D11's rule on grouped CV. Decision threshold: maximize F1 on pooled grouped out-of-fold training predictions over 0.01–0.99 (step 0.01), ties to the value closest to 0.5; frozen in `configs/phase4_final_model.json`. | Adopted in Phase 4 (2026-12-04) |
| D17 | Holdout protocol: `read_split` loads only the training split; `adult_income.holdout` is the only code that opens the holdout file. It runs only if `reports/phase4/04_critic_pre_holdout.md` ends with `VERDICT: GO` and no access is logged. It fits the frozen model on the full training split before reading, logs recorded vs observed SHA-256, saves predictions, and computes all metrics, 95% percentile bootstrap CIs (1,000 resamples, seed 42) and sex/race/age-band subgroups (fixed bands 17-24 … 65+) from the saved predictions. Phase 1 integrity tests rebuild the partitions from raw data instead of parsing the holdout file. | Adopted in Phase 4 (2026-12-04) |
| D18 | Phase 4 agent workflow: data-analyst → feature-engineer → modeling-agent (training side) → critic pre-holdout gate → modeling-agent (single authorized holdout run) → critic post-holdout audit; skill outputs in `reports/phase4/`. | Adopted in Phase 4 (2026-12-04) |
| D19 | (a) `education` is excluded because it maps one-to-one onto `education-num` (CLAUDE.md rule 9); `education-num` is kept. (b) The `log1p` transform of capital gain/loss sketched in §5 is **not adopted**: the final pipeline is the Phase 2 one (median + StandardScaler for numeric features), kept unchanged so that the pre-holdout gate audits the implementation that was compared. This is a known limitation of the linear model (the capital features are ~92–95% zeros with a 99999 cap); it is not leakage. Raised by the Phase 4 feature engineer (R1, R3). | Adopted in Phase 4 (2026-12-04) |
