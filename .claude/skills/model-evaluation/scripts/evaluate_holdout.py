"""Skill model-evaluation: the ONE authorized holdout evaluation (run once, only after the critic's GO).

Calls adult_income.holdout.evaluate_once(), which refuses to run if the holdout was already
accessed or if reports/phase4/04_critic_pre_holdout.md does not end with `VERDICT: GO`. It fits the
frozen final model on the complete training split, reads the holdout once (logging recorded and
observed SHA-256), saves the predictions, and computes every result from the saved predictions.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-evaluation/scripts/evaluate_holdout.py
Output: reports/phase4/holdout_evaluation.json, reports/phase4/holdout_access_log.json,
        reports/phase4_holdout_predictions.csv, reports/phase4_holdout_metrics.json,
        reports/phase4_holdout_subgroups.csv, reports/phase4_holdout_evaluation.md
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income.holdout import HoldoutPaths, evaluate_once, read_log  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "model-evaluation"


def main() -> None:
    require_unchanged_training_split()
    paths = HoldoutPaths()
    results = evaluate_once(paths)
    entry = read_log(paths.log)[0]
    payload = {
        "access_log": "reports/phase4/holdout_access_log.json",
        "accesses_logged": len(read_log(paths.log)),
        "checksum_match": entry["checksum_match"],
        "selected_model": results["selected_model"], "decision_threshold": results["decision_threshold"],
        "rows": results["rows"], "metrics": results["metrics"], "confusion_matrix": results["confusion_matrix"],
        "outputs": ["reports/phase4_holdout_predictions.csv", "reports/phase4_holdout_metrics.json",
                    "reports/phase4_holdout_subgroups.csv", "reports/phase4_holdout_evaluation.md"],
    }
    write_result(SKILL, Path(__file__).name, "holdout_evaluation.json", payload)
    print(f"holdout evaluated once: ROC-AUC {results['metrics']['roc_auc']:.4f}, F1 {results['metrics']['f1']:.4f}")


if __name__ == "__main__":
    main()
