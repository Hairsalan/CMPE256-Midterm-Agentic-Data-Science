"""Candidate models, cross-validation setup and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, make_scorer, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from adult_income import RANDOM_SEED
from adult_income.features import build_pipeline

N_SPLITS = 5

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

# Threshold metrics use the default 0.5 decision threshold. zero_division=0 makes the
# baseline's undefined precision (it never predicts the positive class) score 0 instead of warning.
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

# Phase 4 (final workflow): the full CLAUDE.md rule 7 metric set, scored under grouped CV.
FINAL_METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
FINAL_SCORING = {**SCORING, "balanced_accuracy": "balanced_accuracy"}


def candidate_models() -> dict:
    """The three Phase 2 models, each wrapped in the same preprocessing pipeline."""
    return {
        "DummyClassifier": build_pipeline(DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)),
        "LogisticRegression": build_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        "RandomForestClassifier": build_pipeline(
            RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=RANDOM_SEED)
        ),
    }


def make_cv() -> StratifiedKFold:
    """Phase 2/3 splitter (ungrouped). Superseded by make_grouped_cv() for the final workflow (D15)."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)


def make_grouped_cv() -> StratifiedGroupKFold:
    """Final splitter: identical records (duplicate groups) always fall in the same fold."""
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)


def cross_validate_model(pipeline, X: pd.DataFrame, y: pd.Series, cv=None, n_jobs: int = 1,
                         groups=None, scoring: dict | None = None) -> pd.DataFrame:
    """Run cross-validation; preprocessing is refit inside every training fold.

    Returns one row per fold with test and train scores for every metric. A grouped splitter
    without groups is an error: it never falls back to ungrouped folds.
    """
    cv = cv or make_cv()
    if isinstance(cv, StratifiedGroupKFold) and groups is None:
        raise ValueError("StratifiedGroupKFold requires groups (duplicate group ids)")
    scoring = scoring or SCORING
    results = cross_validate(
        pipeline, X, y, groups=groups, cv=cv, scoring=scoring, return_train_score=True,
        n_jobs=n_jobs, error_score="raise",
    )
    folds = pd.DataFrame({
        **{f"test_{m}": results[f"test_{m}"] for m in scoring},
        **{f"train_{m}": results[f"train_{m}"] for m in scoring},
        "fit_time": results["fit_time"],
    })
    folds.insert(0, "fold", np.arange(1, len(folds) + 1))
    return folds


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """All required metrics for one set of predictions (used for any evaluation set)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
    }
