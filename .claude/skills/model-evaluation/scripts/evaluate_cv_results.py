"""Skill model-evaluation: evaluate cross-validation results and apply the model-selection rule.

Recomputes mean and std from the per-fold scores, checks every required metric is present,
compares each model with the DummyClassifier baseline, flags overfitting, and selects a model
by mean CV ROC-AUC (checked against average precision). Never uses the holdout.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py
Output: reports/phase3/cv_evaluation.json
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income.models import METRICS  # noqa: E402
from adult_income.skill_tools import write_result  # noqa: E402

SKILL = "model-evaluation"
BASELINE = "DummyClassifier"
OVERFIT_WARN_GAP = 0.05  # train minus validation ROC-AUC


def main() -> None:
    folds = pd.read_csv(ROOT / "reports/phase2_cv_folds.csv")
    summary = pd.read_csv(ROOT / "reports/phase2_model_comparison.csv").set_index("model")
    report_md = (ROOT / "reports/phase2_model_comparison.md").read_text(encoding="utf-8")

    recomputed = folds.groupby("model")[[f"test_{m}" for m in METRICS]].agg(["mean", "std"])
    consistency = {
        "all_metrics_present": all(f"{m}_{s}" in summary for m in METRICS for s in ("mean", "std")),
        "five_folds_per_model": bool((folds.groupby("model").size() == 5).all()),
        "summary_matches_folds": all(
            abs(recomputed.loc[name, (f"test_{m}", s)] - summary.loc[name, f"{m}_{s}"]) < 1e-6
            for name in summary.index for m in METRICS for s in ("mean", "std")),
        "report_table_has_mean_and_std": report_md.count("±") >= len(summary) * len(METRICS),
    }

    candidates = summary.drop(index=BASELINE)
    by_auc = candidates["roc_auc_mean"].sort_values(ascending=False)
    best, runner_up = by_auc.index[0], by_auc.index[1]
    gap = by_auc.iloc[0] - by_auc.iloc[1]
    fold_std = max(candidates.loc[best, "roc_auc_std"], candidates.loc[runner_up, "roc_auc_std"])
    train_auc = folds.groupby("model")["train_roc_auc"].mean()

    payload = {
        "inputs": ["reports/phase2_cv_folds.csv", "reports/phase2_model_comparison.csv",
                   "reports/phase2_model_comparison.md"],
        "holdout_used": False,
        "consistency_checks": consistency,
        "beats_baseline": {
            name: {m: bool(candidates.loc[name, f"{m}_mean"] > summary.loc[BASELINE, f"{m}_mean"])
                   for m in ("roc_auc", "average_precision", "f1")}
            for name in candidates.index},
        "selection_rule": "highest mean CV ROC-AUC, confirmed by average precision",
        "selected_model": best,
        "runner_up": runner_up,
        "roc_auc_gap": round(float(gap), 6),
        "roc_auc_gap_in_fold_std_units": round(float(gap / fold_std), 2),
        "average_precision_agrees": bool(candidates.loc[best, "average_precision_mean"]
                                         > candidates.loc[runner_up, "average_precision_mean"]),
        "f1_leader_at_0_5_threshold": str(candidates["f1_mean"].idxmax()),
        "overfitting_gap_train_minus_val_roc_auc": {
            name: round(float(train_auc[name] - summary.loc[name, "roc_auc_mean"]), 4) for name in candidates.index},
        "overfitting_warnings": [name for name in candidates.index
                                 if train_auc[name] - summary.loc[name, "roc_auc_mean"] > OVERFIT_WARN_GAP],
        "report_names_same_best_model": f"**Best model: {best}**" in report_md,
    }
    write_result(SKILL, Path(__file__).name, "cv_evaluation.json", payload)
    print(f"selected: {best} (gap {gap:.4f}, AP agrees: {payload['average_precision_agrees']}); "
          f"overfitting warnings: {payload['overfitting_warnings']}")


if __name__ == "__main__":
    main()
