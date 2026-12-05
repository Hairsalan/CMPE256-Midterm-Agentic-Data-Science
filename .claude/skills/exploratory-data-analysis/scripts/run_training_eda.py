"""Skill exploratory-data-analysis: regenerate the training-only EDA and extract key findings.

Reuses adult_income.eda (Phase 2). Records whether the regenerated report and figures are
byte-identical to the existing ones (a reproducibility check).

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/exploratory-data-analysis/scripts/run_training_eda.py
Output: reports/phase3/eda_findings.json (+ regenerated reports/phase2_eda.md and reports/figures/*.png)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import eda  # noqa: E402
from adult_income.data import POSITIVE_LABEL, TARGET, read_split, sha256  # noqa: E402
from adult_income.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "exploratory-data-analysis"


def main() -> None:
    require_unchanged_training_split()
    outputs = [eda.EDA_REPORT] + sorted(eda.FIGURE_DIR.glob("fig*.png"))
    before = {p.relative_to(ROOT).as_posix(): sha256(p) for p in outputs if p.exists()}

    eda.main()  # reads data/splits/train.csv only

    after = {p.relative_to(ROOT).as_posix(): sha256(p) for p in [eda.EDA_REPORT] + sorted(eda.FIGURE_DIR.glob("fig*.png"))}
    df = read_split("train")
    pos = df[TARGET] == POSITIVE_LABEL

    def rate(mask):
        return round(float(pos[mask].mean()), 4)

    corr = df[NUMERIC_FEATURES + ["fnlwgt"]].assign(target=pos.astype(int)).corr(method="spearman")["target"]
    findings = {
        "positive_rate": round(float(pos.mean()), 4),
        "missingness_vs_target": {
            c: {"missing": rate(df[c].isna()), "present": rate(df[c].notna())}
            for c in ("workclass", "occupation", "native-country")
        },
        "zero_share": {c: round(float((df[c] == 0).mean()), 4) for c in ("capital-gain", "capital-loss")},
        "capital_gain_topcoded_99999": int((df["capital-gain"] == 99999).sum()),
        "spearman_with_target": {c: round(float(v), 4) for c, v in corr.drop("target").items()},
        "education_maps_one_to_one": bool(
            df.groupby("education")["education-num"].nunique().max() == 1
            and df.groupby("education-num")["education"].nunique().max() == 1
        ),
        "categories_below_10_rows": {
            c: [str(k) for k, v in df[c].value_counts().items() if v < 10] for c in CATEGORICAL_FEATURES
        },
        "positive_rate_by_sex": {k: round(float(v), 4) for k, v in df.groupby("sex")[TARGET].apply(lambda s: (s == POSITIVE_LABEL).mean()).items()},
    }
    payload = {
        "input": "data/splits/train.csv",
        "regenerated_outputs": sorted(after),
        "outputs_identical_to_previous": {k: before.get(k) == v for k, v in after.items()},
        "findings": findings,
    }
    write_result(SKILL, Path(__file__).name, "eda_findings.json", payload)
    print(f"identical outputs: {all(payload['outputs_identical_to_previous'].values())}")


if __name__ == "__main__":
    main()
