"""Skill model-evaluation: check the grouped-CV results, select the model and the decision threshold.

1. Recomputes mean and std from the per-fold scores and checks all seven metrics are present.
2. Applies the selection rule (highest grouped-CV ROC-AUC, confirmed by average precision,
   must beat the DummyClassifier) via adult_income.final.select_and_freeze(), which also saves
   the selected model's grouped out-of-fold predictions, selects the F1 threshold from them and
   freezes configs/phase4_final_model.json.
3. Re-derives the threshold from the saved OOF predictions to confirm it.
Training data only; never uses the holdout.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_cv_results.py
Output: reports/phase4/model_selection.json (+ reports/phase4_model_comparison.md,
        reports/phase4_oof_predictions.csv, reports/phase4_threshold_curve.csv, configs/phase4_final_model.json)
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import final  # noqa: E402
from adult_income.evaluation import select_f1_threshold  # noqa: E402
from adult_income.models import FINAL_METRICS  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "model-evaluation"
OVERFIT_WARN_GAP = 0.05  # train minus validation ROC-AUC


def main() -> None:
    require_unchanged_training_split()
    folds = pd.read_csv(final.FOLDS_CSV)
    summary = pd.read_csv(final.COMPARISON_CSV).set_index("model")
    recomputed = folds.groupby("model")[[f"test_{m}" for m in FINAL_METRICS]].agg(["mean", "std"])
    consistency = {
        "all_seven_metrics_present": all(f"{m}_{s}" in summary for m in FINAL_METRICS for s in ("mean", "std")),
        "five_folds_per_model": bool((folds.groupby("model").size() == 5).all()),
        "summary_matches_folds": all(
            abs(recomputed.loc[name, (f"test_{m}", s)] - summary.loc[name, f"{m}_{s}"]) < 1e-6
            for name in summary.index for m in FINAL_METRICS for s in ("mean", "std")),
        "baseline_included": final.BASELINE in summary.index,
    }

    result = final.select_and_freeze()  # training data only
    oof = pd.read_csv(final.OOF_CSV)
    config = json.loads(final.FINAL_CONFIG.read_text(encoding="utf-8"))
    rederived = select_f1_threshold(oof["y_true"], oof["y_score"])["threshold"]
    consistency.update({
        "oof_rows_equal_training_rows": len(oof) == config["data"]["rows"],
        "oof_folds_are_1_to_5": sorted(oof["fold"].unique().tolist()) == [1, 2, 3, 4, 5],
        "threshold_rederived_from_saved_oof": rederived == config["decision_threshold"] == result["threshold"],
        "config_names_selected_model": config["selected_model"] == result["selection"]["selected_model"],
        "report_names_selected_model": f"**Selected model: {config['selected_model']}**"
                                       in final.COMPARISON_MD.read_text(encoding="utf-8"),
    })
    candidates = summary.drop(index=final.BASELINE)
    gaps = {n: round(float(candidates.loc[n, "train_roc_auc_mean"] - candidates.loc[n, "roc_auc_mean"]), 4)
            for n in candidates.index}
    payload = {
        "inputs": ["reports/phase4_cv_folds.csv", "reports/phase4_model_comparison.csv"],
        "holdout_used": False,
        "consistency_checks": consistency, "all_checks_passed": all(consistency.values()),
        "beats_baseline": {n: {m: bool(candidates.loc[n, f"{m}_mean"] > summary.loc[final.BASELINE, f"{m}_mean"])
                               for m in ("roc_auc", "average_precision", "balanced_accuracy", "f1")}
                           for n in candidates.index},
        "leader_per_metric": {m: str(candidates[f"{m}_mean"].idxmax()) for m in FINAL_METRICS},
        "overfitting_gap_train_minus_val_roc_auc": gaps,
        "overfitting_warnings": [n for n, g in gaps.items() if g > OVERFIT_WARN_GAP],
        **result,
    }
    write_result(SKILL, Path(__file__).name, "model_selection.json", payload)
    print(f"selected {config['selected_model']}, threshold {config['decision_threshold']}; "
          f"checks passed: {payload['all_checks_passed']}")


if __name__ == "__main__":
    main()
