"""Skill model-training: re-run the Phase 2 cross-validated training and confirm it reproduces.

Reuses adult_income.train (Phase 2): DummyClassifier, LogisticRegression and RandomForest in the
same preprocessing Pipeline, StratifiedKFold(5, shuffle=True, random_state=42), training split only.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-training/scripts/reproduce_cv.py
Output: reports/phase4/training_run.json (+ regenerated reports/phase2_model_comparison.*,
        reports/phase2_cv_folds.csv, configs/phase2_model_configs.json)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import train  # noqa: E402
from adult_income.data import sha256  # noqa: E402
from adult_income.models import METRICS  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "model-training"
OUTPUTS = ["reports/phase2_model_comparison.csv", "reports/phase2_model_comparison.md",
           "reports/phase2_cv_folds.csv", "configs/phase2_model_configs.json"]


def main() -> None:
    require_unchanged_training_split()
    before = {p: sha256(ROOT / p) for p in OUTPUTS if (ROOT / p).exists()}
    previous = pd.read_csv(ROOT / OUTPUTS[0]) if (ROOT / OUTPUTS[0]).exists() else None

    train.main()  # cross-validation on data/splits/train.csv only

    after = {p: sha256(ROOT / p) for p in OUTPUTS}
    current = pd.read_csv(ROOT / OUTPUTS[0])
    max_diff = None
    if previous is not None:
        cols = [c for c in current.columns if c != "model"]
        max_diff = float((current[cols] - previous[cols]).abs().to_numpy().max())

    payload = {
        "input": "data/splits/train.csv",
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "models": current["model"].tolist(),
        "cv_mean": {r["model"]: {m: round(r[f"{m}_mean"], 6) for m in METRICS} for _, r in current.iterrows()},
        "cv_std": {r["model"]: {m: round(r[f"{m}_std"], 6) for m in METRICS} for _, r in current.iterrows()},
        "outputs": OUTPUTS,
        "outputs_identical_to_previous": {p: before.get(p) == after[p] for p in OUTPUTS},
        "max_abs_metric_difference_vs_previous": max_diff,
    }
    write_result(SKILL, Path(__file__).name, "training_run.json", payload)
    print(f"identical outputs: {all(payload['outputs_identical_to_previous'].values())}, max diff: {max_diff}")


if __name__ == "__main__":
    main()
