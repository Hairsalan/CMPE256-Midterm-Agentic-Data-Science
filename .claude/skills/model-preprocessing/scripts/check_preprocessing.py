"""Skill model-preprocessing: verify the ColumnTransformer pipeline on real cross-validation folds.

For each grouped (StratifiedGroupKFold, duplicate groups) training fold it fits the project preprocessor and checks that
imputation, scaling and rare-category grouping were learned from that fold only, that the
output has no missing values, and that excluded columns cannot affect the output.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/model-preprocessing/scripts/check_preprocessing.py
Output: reports/phase4/preprocessing_check.json
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income.data import read_split  # noqa: E402
from adult_income.features import (  # noqa: E402
    CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, MISSING_CATEGORY, NUMERIC_FEATURES, RARE_CATEGORY_MIN_FREQUENCY,
    build_pipeline, build_preprocessor, split_features_target,
)
from adult_income.models import candidate_models, make_grouped_cv  # noqa: E402
from adult_income.split import duplicate_group_ids  # noqa: E402
from adult_income.skill_tools import require_unchanged_training_split, write_result  # noqa: E402

SKILL = "model-preprocessing"


def main() -> None:
    require_unchanged_training_split()
    df = read_split("train")  # training split only
    X, y = split_features_target(df)

    pre = build_preprocessor()
    transformers = {name: cols for name, _, cols in pre.transformers}
    structure = {
        "is_column_transformer": isinstance(pre, ColumnTransformer),
        "numeric_columns": transformers.get("num") == NUMERIC_FEATURES,
        "categorical_columns": transformers.get("cat") == CATEGORICAL_FEATURES,
        "remainder_dropped": pre.remainder == "drop",
        "all_models_use_pipeline_with_preprocess_first": all(
            isinstance(p, Pipeline) and list(p.named_steps)[0] == "preprocess"
            and isinstance(p.named_steps["preprocess"], ColumnTransformer)
            for p in candidate_models().values()
        ),
        "steps": {"num": [type(s).__name__ for _, s in pre.transformers[0][1].steps],
                  "cat": [type(s).__name__ for _, s in pre.transformers[1][1].steps]},
    }

    folds = []
    full_features = df.drop(columns=["income"])
    groups = duplicate_group_ids(df)  # identical records stay in one fold; not a feature
    for k, (tr, va) in enumerate(make_grouped_cv().split(X, y, groups), 1):
        fitted = build_preprocessor().fit(X.iloc[tr], y.iloc[tr])
        num = fitted.named_transformers_["num"]
        enc = fitted.named_transformers_["cat"].named_steps["encode"]
        learned_rare = {c: sorted(map(str, cats)) for c, cats in zip(CATEGORICAL_FEATURES, enc.infrequent_categories_)
                        if cats is not None}
        fold_counts = {c: X.iloc[tr][c].fillna(MISSING_CATEGORY).value_counts() for c in CATEGORICAL_FEATURES}
        expected_rare = {c: sorted(map(str, vc[vc < RARE_CATEGORY_MIN_FREQUENCY].index))
                         for c, vc in fold_counts.items() if (vc < RARE_CATEGORY_MIN_FREQUENCY).any()}
        out_val = fitted.transform(X.iloc[va])
        # Excluded columns passed in must not change the output.
        with_excluded = build_preprocessor().fit(full_features.iloc[tr], y.iloc[tr])
        tampered = full_features.iloc[va].copy()
        tampered[["sex", "race", "source", "education"]] = "zzz"
        tampered[["fnlwgt", "row_id"]] = 0
        folds.append({
            "fold": k,
            "train_rows": len(tr),
            "scaler_mean_equals_fold_train_mean": bool(np.allclose(
                num.named_steps["scale"].mean_, X.iloc[tr][NUMERIC_FEATURES].mean().to_numpy())),
            "scaler_mean_differs_from_full_train_mean": bool(not np.allclose(
                num.named_steps["scale"].mean_, X[NUMERIC_FEATURES].mean().to_numpy(), rtol=0, atol=1e-12)),
            "infrequent_categories_learned": learned_rare,
            "infrequent_matches_fold_counts": learned_rare == expected_rare,
            "validation_output_has_no_nan": not bool(np.isnan(out_val).any()),
            "output_columns": int(out_val.shape[1]),
            "missing_category_encoded": all(
                f"cat__{c}_{MISSING_CATEGORY}" in fitted.get_feature_names_out()
                for c in ("workclass", "occupation", "native-country")),
            "excluded_columns_have_no_effect": bool(np.array_equal(
                with_excluded.transform(full_features.iloc[va]), with_excluded.transform(tampered))),
        })

    checks_ok = all(v for k, v in structure.items() if isinstance(v, bool)) and all(
        f["scaler_mean_equals_fold_train_mean"] and f["infrequent_matches_fold_counts"]
        and f["validation_output_has_no_nan"] and f["missing_category_encoded"]
        and f["excluded_columns_have_no_effect"] for f in folds)
    payload = {
        "input": "data/splits/train.csv",
        "excluded_columns": sorted(EXCLUDED_COLUMNS),
        "pipeline_repr": repr(build_pipeline(type(candidate_models()["LogisticRegression"].named_steps["model"])())),
        "structure_checks": structure,
        "per_fold": folds,
        "all_checks_passed": checks_ok,
    }
    write_result(SKILL, Path(__file__).name, "preprocessing_check.json", payload)
    print(f"all preprocessing checks passed: {checks_ok}")


if __name__ == "__main__":
    main()
