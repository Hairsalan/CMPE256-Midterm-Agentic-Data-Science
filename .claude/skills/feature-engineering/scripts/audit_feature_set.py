"""Skill feature-engineering: audit the model feature set on the training split.

Checks that every column is either a model feature or explicitly excluded, confirms redundant
columns, screens for target leakage (a single feature that predicts the target almost perfectly)
and measures proxies for the excluded sensitive attributes.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/feature-engineering/scripts/audit_feature_set.py
Output: reports/phase4/feature_audit.json
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income.data import POSITIVE_LABEL, TARGET, read_split  # noqa: E402
from adult_income.features import (  # noqa: E402
    CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, MODEL_FEATURES, NUMERIC_FEATURES, build_preprocessor,
)
from adult_income.models import make_grouped_cv  # noqa: E402
from adult_income.split import duplicate_group_ids  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "feature-engineering"
LEAKAGE_AUC_THRESHOLD = 0.95  # a single feature this predictive would be suspicious for Adult


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a.fillna("Missing"), b.fillna("Missing"))
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def single_feature_auc(df: pd.DataFrame, y: pd.Series, feature: str) -> float:
    """Cross-validated ROC-AUC of a logistic regression on one feature (preprocessing inside CV)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    full = build_preprocessor()
    name = "num" if feature in NUMERIC_FEATURES else "cat"
    step = dict((n, t) for n, t, _ in full.transformers)[name]
    pipe = Pipeline([("pre", ColumnTransformer([(name, step, [feature])])),
                     ("model", LogisticRegression(max_iter=1000))])
    return float(cross_val_score(pipe, df[[feature]], y, groups=duplicate_group_ids(df), cv=make_grouped_cv(),
                                 scoring="roc_auc").mean())


def main() -> None:
    require_unchanged_training_split()
    df = read_split("train")  # training split only
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)

    accounted = set(MODEL_FEATURES) | set(EXCLUDED_COLUMNS)
    structure = {
        "all_features_present_in_data": set(MODEL_FEATURES) <= set(df.columns),
        "features_and_exclusions_disjoint": set(MODEL_FEATURES).isdisjoint(EXCLUDED_COLUMNS),
        "every_column_accounted_for": set(df.columns) <= accounted,
        "unaccounted_columns": sorted(set(df.columns) - accounted),
        "education_redundant_with_education_num": bool(
            df.groupby("education")["education-num"].nunique().max() == 1
            and df.groupby("education-num")["education"].nunique().max() == 1
        ),
    }
    aucs = {f: round(single_feature_auc(df, y, f), 4) for f in MODEL_FEATURES}
    proxies = {
        sensitive: {f: round(cramers_v(df[f], df[sensitive]), 4) for f in CATEGORICAL_FEATURES}
        for sensitive in ("sex", "race")
    }
    husband_wife = df[df["relationship"].isin(["Husband", "Wife"])]
    payload = {
        "input": "data/splits/train.csv",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_columns": EXCLUDED_COLUMNS,
        "structure_checks": structure,
        "single_feature_cv_roc_auc": aucs,
        "leakage_screen": {
            "threshold": LEAKAGE_AUC_THRESHOLD,
            "suspicious_features": [f for f, a in aucs.items() if a >= LEAKAGE_AUC_THRESHOLD],
        },
        "proxy_cramers_v": proxies,
        "relationship_sex_crosstab_husband_wife": {
            f"{r}|{s}": int(n) for (r, s), n in husband_wife.groupby(["relationship", "sex"]).size().items()
        },
    }
    write_result(SKILL, Path(__file__).name, "feature_audit.json", payload)
    print(f"suspicious features: {payload['leakage_screen']['suspicious_features']}; "
          f"top sex proxy: {max(proxies['sex'], key=proxies['sex'].get)}")


if __name__ == "__main__":
    main()
