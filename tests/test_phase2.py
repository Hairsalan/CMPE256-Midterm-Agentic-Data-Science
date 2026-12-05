"""Phase 2 tests: preprocessing pipeline, stratified cross-validation and evaluation metrics.

Uses small synthetic data so the tests are fast and do not depend on the downloaded dataset.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from adult_income import RANDOM_SEED
from adult_income.data import ATTRIBUTE_COLUMNS, NEGATIVE_LABEL, NUMERIC_COLUMNS, POSITIVE_LABEL, TARGET
from adult_income.features import (
    CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, MISSING_CATEGORY, MODEL_FEATURES, NUMERIC_FEATURES,
    build_pipeline, build_preprocessor, split_features_target,
)
from adult_income.models import METRICS, N_SPLITS, candidate_models, compute_metrics, cross_validate_model, make_cv

SRC = Path(__file__).resolve().parents[1] / "src" / "adult_income"


def synthetic_train(n=400, seed=0) -> pd.DataFrame:
    """Rows shaped like data/splits/train.csv, with missing values and a learnable target."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 60, n) for c in NUMERIC_COLUMNS})
    for c in ATTRIBUTE_COLUMNS:
        if c not in NUMERIC_COLUMNS:
            df[c] = pd.Series(rng.choice(["a", "b", "c"], n), dtype="str")
    for c in ("workclass", "occupation", "native-country"):
        df.loc[rng.random(n) < 0.1, c] = np.nan
    df.loc[rng.random(n) < 0.05, "age"] = np.nan  # numeric missing values, to exercise the imputer
    score = df["education-num"].fillna(0) + 20 * (df["relationship"] == "a") + rng.normal(0, 10, n)
    df[TARGET] = np.where(score > np.quantile(score, 0.76), POSITIVE_LABEL, NEGATIVE_LABEL)
    df.insert(0, "source", "train")
    df.insert(0, "row_id", np.arange(n))
    return df


@pytest.fixture
def data():
    return split_features_target(synthetic_train())


# ---------------------------------------------------------------- preprocessing

def test_pipeline_structure():
    pipe = build_pipeline(LogisticRegression())
    assert isinstance(pipe, Pipeline)
    assert isinstance(pipe.named_steps["preprocess"], ColumnTransformer)
    assert list(pipe.named_steps) == ["preprocess", "model"]


def test_preprocessing_pipeline_fits_and_predicts(data):
    X, y = data
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_missing_values_are_imputed(data):
    X, y = data
    assert X.isna().any().any()  # the input really has missing values
    out = build_preprocessor().fit_transform(X, y)
    assert not np.isnan(out).any()


def test_missing_categorical_values_become_missing_category(data):
    X, y = data
    pre = build_preprocessor().fit(X, y)
    names = set(pre.get_feature_names_out())
    for col in ("workclass", "occupation", "native-country"):
        assert f"cat__{col}_{MISSING_CATEGORY}" in names


def test_categorical_features_are_one_hot_encoded(data):
    X, y = data
    pre = build_preprocessor().fit(X, y)
    out = pre.transform(X)
    names = list(pre.get_feature_names_out())
    cat_cols = [i for i, n in enumerate(names) if n.startswith("cat__")]
    assert cat_cols, "no encoded categorical columns"
    block = out[:, cat_cols]
    assert set(np.unique(block)) <= {0.0, 1.0}
    # each categorical feature contributes exactly one active indicator per row
    for col in CATEGORICAL_FEATURES:
        idx = [i for i, n in enumerate(names) if n.startswith(f"cat__{col}_")]
        assert np.all(out[:, idx].sum(axis=1) == 1)


def test_numeric_features_are_scaled(data):
    X, y = data
    pre = build_preprocessor().fit(X, y)
    out = pre.transform(X)
    names = list(pre.get_feature_names_out())
    num = out[:, [names.index(f"num__{c}") for c in NUMERIC_FEATURES]]
    assert np.allclose(num.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(num.std(axis=0), 1, atol=1e-9)


def test_rare_categories_are_learned_from_the_fitting_data_only():
    """A category with >= 10 rows overall but < 10 rows in the fitting subset must be grouped as
    infrequent: grouping is decided by the data the Pipeline is fit on (a CV training fold),
    never precomputed on the whole training set."""
    df = synthetic_train(n=400)
    df.loc[:11, "occupation"] = "rare-job"  # 12 rows overall
    X, y = split_features_target(df)
    fit_rows = X.index[8:]  # leaves only 4 "rare-job" rows in the fitting data
    pre = build_preprocessor().fit(X.loc[fit_rows], y.loc[fit_rows])
    encoder = pre.named_transformers_["cat"].named_steps["encode"]
    infrequent = dict(zip(CATEGORICAL_FEATURES, encoder.infrequent_categories_))
    assert "rare-job" in list(infrequent["occupation"])
    full = build_preprocessor().fit(X, y).named_transformers_["cat"].named_steps["encode"]
    full_infrequent = dict(zip(CATEGORICAL_FEATURES, full.infrequent_categories_))["occupation"]
    assert full_infrequent is None or "rare-job" not in list(full_infrequent)


def test_unseen_category_does_not_break_prediction(data):
    X, y = data
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    new = X.head(3).copy()
    new["occupation"] = "Never-seen-before"
    assert pipe.predict_proba(new).shape == (3, 2)


# ---------------------------------------------------------------- excluded columns

def test_feature_lists_exclude_forbidden_columns():
    assert set(MODEL_FEATURES).isdisjoint(EXCLUDED_COLUMNS)
    for col in ("income", "fnlwgt", "sex", "race", "row_id", "source"):
        assert col in EXCLUDED_COLUMNS


def test_split_features_target_drops_excluded_columns():
    X, y = split_features_target(synthetic_train())
    assert list(X.columns) == MODEL_FEATURES
    assert set(X.columns).isdisjoint(EXCLUDED_COLUMNS)
    assert set(y.unique()) <= {0, 1}


def test_excluded_columns_cannot_influence_the_model():
    """Even if excluded columns are passed in, the preprocessor drops them: changing them changes nothing."""
    df = synthetic_train()
    full = df.drop(columns=[TARGET])
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    pre = build_preprocessor().fit(full, y)
    assert not any(c in n for n in pre.get_feature_names_out() for c in ("fnlwgt", "sex", "race", "row_id", "source", "education_"))
    tampered = full.copy()
    tampered["sex"], tampered["race"] = "zzz", "zzz"
    tampered["fnlwgt"] = 1
    tampered["row_id"], tampered["source"] = 0, "test"
    assert np.array_equal(pre.transform(full), pre.transform(tampered))


# ---------------------------------------------------------------- cross-validation

def test_cv_is_stratified_5_fold_with_seed_42():
    cv = make_cv()
    assert isinstance(cv, StratifiedKFold)
    assert cv.n_splits == N_SPLITS == 5
    assert cv.shuffle is True
    assert cv.random_state == RANDOM_SEED == 42


def test_cv_folds_preserve_class_balance(data):
    X, y = data
    overall = y.mean()
    for _, val_idx in make_cv().split(X, y):
        assert abs(y.iloc[val_idx].mean() - overall) < 0.02


class FitSpy(BaseEstimator, TransformerMixin):
    """Pass-through transformer that records the row ids of the data it is fit on."""

    fitted_on: list = []  # class-level so it survives sklearn's cloning

    def fit(self, X, y=None):
        FitSpy.fitted_on.append(set(X.index))
        return self

    def transform(self, X):
        return X


def test_preprocessing_is_fit_only_on_training_folds(data):
    X, y = data
    FitSpy.fitted_on = []
    pipe = Pipeline([("spy", FitSpy()), ("preprocess", build_preprocessor()),
                     ("model", LogisticRegression(max_iter=1000))])
    cross_validate_model(pipe, X, y, cv=make_cv(), n_jobs=1)
    folds = list(make_cv().split(X, y))
    assert len(FitSpy.fitted_on) == len(folds)
    for fitted_rows, (train_idx, val_idx) in zip(FitSpy.fitted_on, folds):
        assert fitted_rows == set(X.index[train_idx])
        assert fitted_rows.isdisjoint(X.index[val_idx])


def test_all_models_share_the_same_preprocessing():
    models = candidate_models()
    assert set(models) == {"DummyClassifier", "LogisticRegression", "RandomForestClassifier"}
    params = [repr(p.named_steps["preprocess"]) for p in models.values()]
    assert len(set(params)) == 1
    for name, pipe in models.items():
        if hasattr(pipe.named_steps["model"], "random_state"):
            assert pipe.named_steps["model"].random_state == RANDOM_SEED


# ---------------------------------------------------------------- evaluation

def test_cross_validation_reports_all_metrics(data):
    X, y = data
    folds = cross_validate_model(build_pipeline(LogisticRegression(max_iter=1000)), X, y, n_jobs=1)
    assert len(folds) == 5
    for m in METRICS:
        assert folds[f"test_{m}"].between(0, 1).all()
        assert folds[f"train_{m}"].between(0, 1).all()


def test_dummy_baseline_metrics(data):
    X, y = data
    folds = cross_validate_model(build_pipeline(DummyClassifier(strategy="most_frequent")), X, y, n_jobs=1)
    assert np.allclose(folds["test_roc_auc"], 0.5)
    assert np.allclose(folds["test_recall"], 0)
    assert np.allclose(folds["test_precision"], 0)


def test_compute_metrics_returns_all_required_metrics():
    # Hand-checked example: predictions at 0.5 are [0,0,1,1,0,0]; only the last row is wrong.
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.4, 0.8, 0.6, 0.3, 0.2])
    y_pred = (y_score >= 0.5).astype(int)
    m = compute_metrics(y_true, y_pred, y_score)
    assert set(m) == set(METRICS)
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert m["precision"] == pytest.approx(1.0)  # TP=2, FP=0
    assert m["recall"] == pytest.approx(2 / 3)  # TP=2, FN=1
    assert m["f1"] == pytest.approx(0.8)
    assert m["roc_auc"] == pytest.approx(7 / 9)  # 7 of 9 positive/negative pairs ranked correctly
    assert m["average_precision"] == pytest.approx((1 + 1 + 3 / 5) / 3)


# ---------------------------------------------------------------- holdout isolation

@pytest.mark.parametrize("module", ["eda.py", "train.py", "features.py", "models.py"])
def test_phase2_code_never_reads_the_holdout(module):
    """Phase 2 code may only load the training split: every read_split() call must read "train",
    and nothing may name the holdout split or its file."""
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "read_split":
            assert isinstance(node.args[0], ast.Constant) and node.args[0].value == "train"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value != "holdout"
            assert "holdout.csv" not in node.value
        if isinstance(node, ast.Name):
            assert "holdout" not in node.id.lower()
