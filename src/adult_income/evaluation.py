"""Evaluation of saved predictions: metrics, confusion matrix, threshold rule, subgroups, bootstrap CIs.

Every function works on arrays of true labels (0/1) and positive-class scores, so the same code
scores out-of-fold training predictions and the final holdout predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from adult_income import RANDOM_SEED

EVAL_METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

# Threshold rule (D16): candidate thresholds 0.01, 0.02, ..., 0.99; choose the one with the highest
# F1 on pooled out-of-fold training predictions; ties go to the threshold closest to 0.5.
THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)

# Fixed (not learned) age bands for subgroup analysis.
AGE_BINS = [16, 24, 34, 44, 54, 64, 200]
AGE_LABELS = ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]
SUBGROUP_COLUMNS = ["sex", "race", "age_band"]
SMALL_GROUP_N = 100

N_BOOTSTRAP = 1000


def predict_at(y_score, threshold: float) -> np.ndarray:
    return (np.asarray(y_score) >= threshold).astype(int)


def confusion_counts(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def classification_metrics(y_true, y_score, threshold: float) -> dict:
    """The seven required metrics plus the confusion matrix at one decision threshold.

    Ranking metrics are NaN when only one class is present (possible in small subgroups).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = predict_at(y_score, threshold)
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if both else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if both else float("nan"),
        "average_precision": float(average_precision_score(y_true, y_score)) if y_true.any() else float("nan"),
        "confusion_matrix": confusion_counts(y_true, y_pred),
    }


def f1_by_threshold(y_true, y_score, grid=THRESHOLD_GRID) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int)
    return pd.DataFrame({"threshold": grid,
                         "f1": [f1_score(y_true, predict_at(y_score, t), zero_division=0) for t in grid]})


def select_f1_threshold(y_true, y_score, grid=THRESHOLD_GRID) -> dict:
    """Apply the documented F1 rule to (out-of-fold training) predictions."""
    table = f1_by_threshold(y_true, y_score, grid)
    best = table["f1"].max()
    tied = table[np.isclose(table["f1"], best, rtol=0, atol=1e-12)].copy()
    tied["distance_to_0_5"] = (tied["threshold"] - 0.5).abs()
    chosen = float(tied.sort_values(["distance_to_0_5", "threshold"]).iloc[0]["threshold"])
    return {"threshold": chosen, "f1": float(best), "n_tied": int(len(tied)), "table": table}


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["age_band"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    return out


def subgroup_table(pred: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Metrics per sex, race and age band at the same (final) threshold.

    `pred` needs columns y_true, y_score, sex, race, age.
    """
    pred = add_age_band(pred)
    rows = []
    for col in SUBGROUP_COLUMNS:
        for group, part in pred.groupby(col, sort=True):
            m = classification_metrics(part["y_true"], part["y_score"], threshold)
            cm = m.pop("confusion_matrix")
            negatives = cm["tn"] + cm["fp"]
            rows.append({
                "attribute": col, "group": group, "n": len(part), "positives": int(part["y_true"].sum()),
                "base_rate": float(part["y_true"].mean()),
                "selection_rate": float(predict_at(part["y_score"], threshold).mean()),
                **m,
                "false_positive_rate": cm["fp"] / negatives if negatives else float("nan"),
                **cm, "small_group": len(part) < SMALL_GROUP_N,
            })
    return pd.DataFrame(rows)


def bootstrap_ci(y_true, y_score, threshold: float, n_boot: int = N_BOOTSTRAP,
                 seed: int = RANDOM_SEED, level: float = 0.95) -> dict:
    """Percentile bootstrap confidence intervals for every metric (rows resampled with replacement)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    samples = {m: [] for m in EVAL_METRICS}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = classification_metrics(y_true[idx], y_score[idx], threshold)
        for k in EVAL_METRICS:
            samples[k].append(m[k])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: {"low": float(np.nanpercentile(v, lo)), "high": float(np.nanpercentile(v, hi))}
            for k, v in samples.items()}
