"""Model feature definitions and the scikit-learn preprocessing pipeline.

All learned preprocessing (imputation, scaling, encoding) lives in the ColumnTransformer
built here, so it is fit only on whatever data the enclosing Pipeline is fit on
(training folds during cross-validation).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from adult_income.data import POSITIVE_LABEL, TARGET

NUMERIC_FEATURES = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_FEATURES = ["workclass", "marital-status", "occupation", "relationship", "native-country"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Never model inputs (docs/plan.md D2, D3, D9 and CLAUDE.md rules 9-10).
EXCLUDED_COLUMNS = {
    TARGET: "target",
    "fnlwgt": "census sampling weight (D2)",
    "sex": "kept for fairness analysis only (D3)",
    "race": "kept for fairness analysis only (D3)",
    "row_id": "provenance (D9)",
    "source": "provenance (D9)",
    "education": "redundant with education-num (one-to-one mapping)",
}
FAIRNESS_COLUMNS = ["sex", "race", "age"]

MISSING_CATEGORY = "Missing"
RARE_CATEGORY_MIN_FREQUENCY = 10


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features X (only MODEL_FEATURES) and binary target y (1 = >50K)."""
    X = df[MODEL_FEATURES].copy()
    y = (df[TARGET] == POSITIVE_LABEL).astype(int).rename(TARGET)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: impute + scale numeric features; impute + one-hot encode categoricals.

    Missing categorical values become an explicit "Missing" category (missingness in
    workclass/occupation is informative). Categories seen fewer than
    RARE_CATEGORY_MIN_FREQUENCY times in the fitting data are grouped as infrequent, and
    categories never seen during fitting are mapped to the infrequent bucket.
    Any column not listed (including all excluded columns) is dropped.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
        ("encode", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=RARE_CATEGORY_MIN_FREQUENCY,
            sparse_output=False,
        )),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(model) -> Pipeline:
    """Full model pipeline: identical preprocessing for every model, then the estimator."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])
