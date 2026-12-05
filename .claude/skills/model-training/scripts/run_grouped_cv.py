"""Skill model-training: grouped 5-fold cross-validation of the three candidate models.

Reuses adult_income.final.run_grouped_cv(): duplicate group ids (all 14 original attributes,
target and provenance excluded) -> StratifiedGroupKFold(5, shuffle=True, random_state=42);
DummyClassifier, LogisticRegression and RandomForest in the shared preprocessing Pipeline;
seven metrics. Training split only. It also confirms the outputs reproduce exactly.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-training/scripts/run_grouped_cv.py
Output: reports/phase4/grouped_cv_run.json (+ reports/phase4_model_comparison.csv,
        reports/phase4_cv_folds.csv, reports/phase4_cv_fold_distribution.csv)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import final  # noqa: E402
from adult_income.data import sha256  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "model-training"


def main() -> None:
    require_unchanged_training_split()
    outputs = [final.COMPARISON_CSV, final.FOLDS_CSV, final.DISTRIBUTION_CSV]
    before = {p.name: sha256(p) for p in outputs if p.exists()}

    result = final.run_grouped_cv()  # training split only

    after = {p.name: sha256(p) for p in outputs}
    result["outputs_identical_to_previous_run"] = {k: before.get(k) == v for k, v in after.items()} if before else None
    checks = {
        "no_group_crosses_folds": result["groups_crossing_folds_total"] == 0,
        "every_group_in_exactly_one_validation_fold": result["every_group_in_exactly_one_validation_fold"],
        "group_ids_not_in_model_features": result["model_input_columns_are_exactly_model_features"],
        "fold_positive_rates_within_1pp": max(abs(f["validation_positive_rate"] - f["train_positive_rate"])
                                              for f in result["fold_distribution"]) < 0.01,
    }
    write_result(SKILL, Path(__file__).name, "grouped_cv_run.json",
                 {"checks": checks, "all_checks_passed": all(checks.values()), **result})
    print(f"grouped CV checks passed: {all(checks.values())}")


if __name__ == "__main__":
    main()
