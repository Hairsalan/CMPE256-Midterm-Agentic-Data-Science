"""Phase 4 final workflow on the TRAINING split only: grouped CV, model selection, OOF threshold.

1. run_grouped_cv(): duplicate groups -> StratifiedGroupKFold(5, shuffle=True, random_state=42);
   verifies no group crosses folds, records each fold's class distribution, and compares the
   DummyClassifier, LogisticRegression and RandomForest on all seven metrics.
2. select_and_freeze(): selects the model from the grouped CV results (ROC-AUC, checked with
   average precision), saves its grouped out-of-fold predictions, selects the F1 threshold from
   those saved predictions, and freezes everything in configs/phase4_final_model.json.

The holdout is never read here; it is evaluated once by adult_income.holdout after the critic's GO.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from adult_income import RANDOM_SEED
from adult_income.data import POSITIVE_LABEL, PROJECT_ROOT, SPLIT_DIR, TARGET, sha256
from adult_income.evaluation import THRESHOLD_GRID, classification_metrics, select_f1_threshold
from adult_income.features import MODEL_FEATURES, split_features_target
from adult_income.models import (
    FINAL_METRICS, FINAL_SCORING, N_SPLITS, candidate_models, cross_validate_model, make_grouped_cv,
)
from adult_income.split import duplicate_group_ids
from adult_income.train import PRIMARY_METRIC, SECONDARY_METRIC, json_safe, model_configs, verified_training_data

REPORTS = PROJECT_ROOT / "reports"
COMPARISON_CSV = REPORTS / "phase4_model_comparison.csv"
FOLDS_CSV = REPORTS / "phase4_cv_folds.csv"
DISTRIBUTION_CSV = REPORTS / "phase4_cv_fold_distribution.csv"
OOF_CSV = REPORTS / "phase4_oof_predictions.csv"
THRESHOLD_CSV = REPORTS / "phase4_threshold_curve.csv"
COMPARISON_MD = REPORTS / "phase4_model_comparison.md"
FINAL_CONFIG = PROJECT_ROOT / "configs" / "phase4_final_model.json"
BASELINE = "DummyClassifier"
CV_DESCRIPTION = f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_SEED})"
GROUP_DESCRIPTION = ("duplicate_group_ids(): identical values on all 14 original attributes "
                     "(target `income` and provenance `row_id`/`source` excluded); never a model feature")
THRESHOLD_RULE = ("maximize F1 on pooled grouped out-of-fold training predictions over thresholds "
                  "0.01, 0.02, ..., 0.99; ties go to the threshold closest to 0.5")
NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "precision": "Precision",
         "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "Avg. precision"}


def training_data():
    """Verified training split, features/target and duplicate group ids (groups are not features)."""
    df = verified_training_data()
    X, y = split_features_target(df)
    groups = duplicate_group_ids(df)
    return df, X, y, groups


def grouped_folds(X, y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(make_grouped_cv().split(X, y, groups))


def fold_distribution(y, groups, folds) -> pd.DataFrame:
    """Class distribution of every validation fold and the number of groups crossing its boundary."""
    sizes = groups.map(groups.value_counts())
    rows = []
    for k, (tr, va) in enumerate(folds, 1):
        crossing = set(groups.iloc[tr]) & set(groups.iloc[va])
        rows.append({
            "fold": k, "train_rows": len(tr), "validation_rows": len(va),
            "validation_positives": int(y.iloc[va].sum()), "validation_negatives": int((1 - y.iloc[va]).sum()),
            "validation_positive_rate": float(y.iloc[va].mean()), "train_positive_rate": float(y.iloc[tr].mean()),
            "validation_rows_in_duplicate_groups": int((sizes.iloc[va] > 1).sum()),
            "groups_crossing_train_validation": len(crossing),
        })
    return pd.DataFrame(rows)


def groups_in_one_validation_fold(groups, folds) -> bool:
    fold_of = pd.Series(0, index=groups.index)
    for k, (_, va) in enumerate(folds, 1):
        fold_of.iloc[va] = k
    return bool((fold_of > 0).all() and (fold_of.groupby(groups).nunique() == 1).all())


def summarize(folds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, f in folds.items():
        row = {"model": name}
        for m in FINAL_METRICS:
            row[f"{m}_mean"] = f[f"test_{m}"].mean()
            row[f"{m}_std"] = f[f"test_{m}"].std(ddof=1)
        row["train_roc_auc_mean"] = f["train_roc_auc"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def run_grouped_cv() -> dict:
    """Grouped 5-fold CV of the three candidate models on the training split."""
    df, X, y, groups = training_data()
    folds = grouped_folds(X, y, groups)
    distribution = fold_distribution(y, groups, folds)
    one_fold = groups_in_one_validation_fold(groups, folds)
    if distribution["groups_crossing_train_validation"].sum() or not one_fold:
        raise RuntimeError("duplicate groups cross cross-validation folds")

    results = {}
    for name, pipe in candidate_models().items():
        results[name] = cross_validate_model(pipe, X, y, cv=make_grouped_cv(), groups=groups,
                                             scoring=FINAL_SCORING, n_jobs=-1)
        print(f"{name}: grouped CV ROC-AUC {results[name]['test_roc_auc'].mean():.4f}")
    summary = summarize(results)

    summary.to_csv(COMPARISON_CSV, index=False, float_format="%.6f", lineterminator="\n")
    pd.concat([f.drop(columns="fit_time").assign(model=n) for n, f in results.items()]).to_csv(
        FOLDS_CSV, index=False, float_format="%.6f", lineterminator="\n")
    distribution.to_csv(DISTRIBUTION_CSV, index=False, float_format="%.6f", lineterminator="\n")

    sizes = groups.value_counts()
    conflicting = df.groupby(groups)[TARGET].nunique()
    return {
        "cv": CV_DESCRIPTION, "groups": GROUP_DESCRIPTION, "rows": len(df), "n_groups": int(groups.nunique()),
        "duplicate_groups": int((sizes > 1).sum()), "rows_in_duplicate_groups": int(sizes[sizes > 1].sum()),
        "conflicting_label_groups": int((conflicting > 1).sum()),
        "groups_crossing_folds_total": int(distribution["groups_crossing_train_validation"].sum()),
        "every_group_in_exactly_one_validation_fold": one_fold,
        "model_input_columns_are_exactly_model_features": list(X.columns) == MODEL_FEATURES,
        "fold_distribution": distribution.to_dict(orient="records"),
        "outputs": [p.relative_to(PROJECT_ROOT).as_posix() for p in (COMPARISON_CSV, FOLDS_CSV, DISTRIBUTION_CSV)],
    }


def select_model(summary: pd.DataFrame) -> dict:
    """Rule (D11, applied to grouped CV): highest mean ROC-AUC among trained models, confirmed by
    average precision; the winner must beat the DummyClassifier on both."""
    s = summary.set_index("model")
    candidates = s.drop(index=BASELINE)
    best = candidates[f"{PRIMARY_METRIC}_mean"].idxmax()
    runner_up = candidates.drop(index=best)[f"{PRIMARY_METRIC}_mean"].idxmax()
    beats = all(s.loc[best, f"{m}_mean"] > s.loc[BASELINE, f"{m}_mean"] for m in (PRIMARY_METRIC, SECONDARY_METRIC))
    if not beats:
        raise RuntimeError(f"{best} does not beat the {BASELINE} baseline")
    d_auc = s.loc[best, "roc_auc_mean"] - s.loc[runner_up, "roc_auc_mean"]
    return {
        "selected_model": best, "runner_up": runner_up,
        "roc_auc_difference": float(d_auc),
        "roc_auc_difference_in_fold_std": float(d_auc / max(s.loc[best, "roc_auc_std"], s.loc[runner_up, "roc_auc_std"])),
        "average_precision_agrees": bool(s.loc[best, "average_precision_mean"] > s.loc[runner_up, "average_precision_mean"]),
        "beats_baseline_on_roc_auc_and_average_precision": beats,
    }


def save_oof_predictions(model_name: str, df, X, y, groups) -> pd.DataFrame:
    """Grouped out-of-fold positive-class probabilities for every training row (full precision)."""
    folds = grouped_folds(X, y, groups)
    fold_id = np.zeros(len(X), dtype=int)
    for k, (_, va) in enumerate(folds, 1):
        fold_id[va] = k
    scores = cross_val_predict(candidate_models()[model_name], X, y, groups=groups, cv=make_grouped_cv(),
                               method="predict_proba", n_jobs=-1)[:, 1]
    oof = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "fold": fold_id, "y_true": y.to_numpy(), "y_score": scores})
    oof.to_csv(OOF_CSV, index=False, lineterminator="\n")  # default float format round-trips exactly
    return oof


def per_fold_f1(oof: pd.DataFrame, threshold: float) -> pd.Series:
    return pd.Series({k: classification_metrics(f["y_true"], f["y_score"], threshold)["f1"]
                      for k, f in oof.groupby("fold")})


def fmt(row, m) -> str:
    return f"{row[f'{m}_mean']:.4f} ± {row[f'{m}_std']:.4f}"


def write_report(summary, distribution, selection, thr, oof_metrics, oof_default, f1_folds, f1_folds_default, n_rows,
                 train_hash) -> None:
    s = summary.set_index("model")
    best, other = selection["selected_model"], selection["runner_up"]
    table = ["| Model | " + " | ".join(NAMES[m] for m in FINAL_METRICS) + " |",
             "|---|" + "---:|" * len(FINAL_METRICS)]
    table += [f"| {name} | " + " | ".join(fmt(r, m) for m in FINAL_METRICS) + " |" for name, r in s.iterrows()]
    dist = ["| Fold | Train rows | Validation rows | Validation >50K | Validation positive rate | "
            "Rows in duplicate groups | Groups crossing train/validation |", "|---:|---:|---:|---:|---:|---:|---:|"]
    dist += [f"| {r.fold} | {r.train_rows:,} | {r.validation_rows:,} | {r.validation_positives:,} | "
             f"{r.validation_positive_rate:.4f} | {r.validation_rows_in_duplicate_groups} | "
             f"{r.groups_crossing_train_validation} |" for r in distribution.itertuples()]
    cm = oof_metrics["confusion_matrix"]
    phase2 = REPORTS / "phase2_model_comparison.csv"
    ungrouped = pd.read_csv(phase2).set_index("model") if phase2.exists() else None
    lines = [
        "# Phase 4: Final Model Comparison with Grouped Cross-Validation",
        "",
        f"Data: `data/splits/train.csv` only ({n_rows:,} rows, SHA-256 `{train_hash[:16]}…` verified). "
        "The holdout was **not** used for anything in this report.",
        "",
        f"Cross-validation: `{CV_DESCRIPTION}` with groups = {GROUP_DESCRIPTION}. "
        "Each model uses the same preprocessing Pipeline, refit inside every training fold. Values are "
        "mean ± standard deviation over the 5 validation folds; threshold metrics in this table use 0.5.",
        "",
        "## Fold integrity and class distribution",
        "",
        *dist,
        "",
        f"No duplicate group crosses a train/validation boundary (total crossings: "
        f"{int(distribution['groups_crossing_train_validation'].sum())}); every group sits in exactly one validation fold.",
        "",
        "## Model comparison (grouped 5-fold CV)",
        "",
        *table,
        "",
        "## Model selection",
        "",
        f"**Selected model: {best}** - highest mean grouped-CV ROC-AUC ({s.loc[best, 'roc_auc_mean']:.4f} vs "
        f"{other} {s.loc[other, 'roc_auc_mean']:.4f}; difference {selection['roc_auc_difference']:+.4f} = "
        f"{selection['roc_auc_difference_in_fold_std']:.1f}× the larger fold std). Average precision "
        + ("**agrees** " if selection["average_precision_agrees"] else "**disagrees** ")
        + f"({s.loc[best, 'average_precision_mean']:.4f} vs {s.loc[other, 'average_precision_mean']:.4f}). "
        f"It beats the DummyClassifier (ROC-AUC {s.loc[BASELINE, 'roc_auc_mean']:.4f}, average precision "
        f"{s.loc[BASELINE, 'average_precision_mean']:.4f}, balanced accuracy {s.loc[BASELINE, 'balanced_accuracy_mean']:.4f}).",
        "",
        *[f"- Overfitting check, {n}: train ROC-AUC {s.loc[n, 'train_roc_auc_mean']:.4f} vs validation "
          f"{s.loc[n, 'roc_auc_mean']:.4f} (gap {s.loc[n, 'train_roc_auc_mean'] - s.loc[n, 'roc_auc_mean']:+.4f})."
          for n in s.index if n != BASELINE],
    ]
    threshold_metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    leads = [NAMES[m] for m in threshold_metrics if s.loc[other, f"{m}_mean"] > s.loc[best, f"{m}_mean"]]
    if leads:
        lines.append(f"- At the default 0.5 threshold {other} is ahead on {', '.join(leads)}. These metrics depend "
                     "on the threshold (chosen below for the selected model), so they are not the selection criterion.")
    if ungrouped is not None:
        lines.append("- Effect of grouping (vs the ungrouped Phase 2 CV): " + "; ".join(
            f"{n} ROC-AUC {ungrouped.loc[n, 'roc_auc_mean']:.6f} → {s.loc[n, 'roc_auc_mean']:.6f}"
            for n in s.index if n != BASELINE) + ".")
    lines += [
        "",
        "## Decision threshold (training out-of-fold predictions only)",
        "",
        f"Rule: {THRESHOLD_RULE}. Applied to the {best} grouped out-of-fold predictions saved in "
        f"`reports/phase4_oof_predictions.csv` (one score per training row, from the fold model that did not see it).",
        "",
        f"**Selected threshold: {thr['threshold']:.2f}** (pooled OOF F1 {thr['f1']:.4f}; {thr['n_tied']} grid point(s) "
        f"at the maximum). At the default 0.5 the pooled OOF F1 is {oof_default['f1']:.4f}.",
        "",
        f"- Per-fold F1 at {thr['threshold']:.2f}: {f1_folds.mean():.4f} ± {f1_folds.std(ddof=1):.4f} "
        f"(at 0.5: {f1_folds_default.mean():.4f} ± {f1_folds_default.std(ddof=1):.4f}); higher in "
        f"{int((f1_folds > f1_folds_default).sum())} of {len(f1_folds)} folds.",
        "- Justification: F1 balances precision and recall for the minority >50K class (about 24% of rows). "
        "The 0.5 default ignores the class imbalance and favours precision over recall.",
        "",
        "| OOF metric at the selected threshold | Value | At 0.5 |",
        "|---|---:|---:|",
        *[f"| {NAMES[m]} | {oof_metrics[m]:.4f} | {oof_default[m]:.4f} |" for m in FINAL_METRICS],
        "",
        f"OOF confusion matrix at {thr['threshold']:.2f}: TN {cm['tn']:,}, FP {cm['fp']:,}, FN {cm['fn']:,}, TP {cm['tp']:,}.",
        "",
        "Frozen configuration: `configs/phase4_final_model.json`. F1 by threshold: `reports/phase4_threshold_curve.csv`. "
        "Per-fold scores: `reports/phase4_cv_folds.csv`; fold distribution: `reports/phase4_cv_fold_distribution.csv`.",
        "",
    ]
    COMPARISON_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def select_and_freeze() -> dict:
    """Select the model from saved grouped-CV results, select the OOF threshold, freeze the config."""
    df, X, y, groups = training_data()
    summary = pd.read_csv(COMPARISON_CSV)
    distribution = pd.read_csv(DISTRIBUTION_CSV)
    selection = select_model(summary)
    best = selection["selected_model"]

    save_oof_predictions(best, df, X, y, groups)
    oof = pd.read_csv(OOF_CSV)  # the threshold is chosen from the SAVED predictions
    thr = select_f1_threshold(oof["y_true"], oof["y_score"])
    thr["table"].to_csv(THRESHOLD_CSV, index=False, float_format="%.6f", lineterminator="\n")
    oof_metrics = classification_metrics(oof["y_true"], oof["y_score"], thr["threshold"])
    oof_default = classification_metrics(oof["y_true"], oof["y_score"], 0.5)
    f1_folds, f1_folds_default = per_fold_f1(oof, thr["threshold"]), per_fold_f1(oof, 0.5)

    train_hash = sha256(SPLIT_DIR / "train.csv")
    pipe = candidate_models()[best]
    config = model_configs({best: pipe}, train_hash, len(df))
    config.update({
        "phase": 4,
        "positive_label": POSITIVE_LABEL,
        "cross_validation": {"splitter": "StratifiedGroupKFold", "n_splits": N_SPLITS, "shuffle": True,
                             "random_state": RANDOM_SEED, "groups": GROUP_DESCRIPTION},
        "metrics": FINAL_METRICS,
        "selection": {"rule": "highest mean grouped-CV ROC-AUC among trained models, checked with average "
                              "precision; must beat DummyClassifier", **selection},
        "selected_model": best,
        "estimator": type(pipe.named_steps["model"]).__name__,
        "params": json_safe(pipe.named_steps["model"].get_params()),
        "decision_threshold": thr["threshold"],
        "threshold_selection": {"rule": THRESHOLD_RULE, "grid": [float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1]), 0.01],
                                "oof_f1": thr["f1"], "oof_f1_at_0_5": oof_default["f1"], "source": "reports/phase4_oof_predictions.csv"},
        "evidence_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in (COMPARISON_CSV, OOF_CSV)},
    })
    config.pop("models", None)
    FINAL_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_report(summary, distribution, selection, thr, oof_metrics, oof_default, f1_folds, f1_folds_default,
                 len(df), train_hash)
    print(f"Selected {best}; threshold {thr['threshold']:.2f} (OOF F1 {thr['f1']:.4f})")
    return {"selection": selection, "threshold": thr["threshold"], "oof_f1": thr["f1"], "oof_f1_at_0_5": oof_default["f1"],
            "n_tied": thr["n_tied"], "oof_metrics_at_threshold": oof_metrics, "oof_metrics_at_0_5": oof_default,
            "per_fold_f1_at_threshold": f1_folds.round(6).tolist(), "per_fold_f1_at_0_5": f1_folds_default.round(6).tolist()}


def main() -> None:
    run_grouped_cv()
    select_and_freeze()
