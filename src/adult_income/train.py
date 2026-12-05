"""Phase 2 model comparison with stratified 5-fold cross-validation on the TRAINING split only.

Writes:
- reports/phase2_model_comparison.md   comparison table + model selection explanation
- reports/phase2_model_comparison.csv  mean and std of every metric per model
- reports/phase2_cv_folds.csv          every fold's train and validation scores
- configs/phase2_model_configs.json    features, preprocessing, model parameters, CV setup, data hash
"""

from __future__ import annotations

import json
import platform

import numpy as np
import pandas as pd
import sklearn

from adult_income import RANDOM_SEED
from adult_income.data import CHECKSUM_FILE, PROJECT_ROOT, SPLIT_DIR, read_split, sha256
from adult_income.features import (
    CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, MISSING_CATEGORY, NUMERIC_FEATURES,
    RARE_CATEGORY_MIN_FREQUENCY, split_features_target,
)
from adult_income.models import METRICS, N_SPLITS, candidate_models, cross_validate_model, make_cv

REPORT_DIR = PROJECT_ROOT / "reports"
CONFIG_DIR = PROJECT_ROOT / "configs"
PRIMARY_METRIC = "roc_auc"
SECONDARY_METRIC = "average_precision"
METRIC_NAMES = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "roc_auc": "ROC-AUC", "average_precision": "Average precision",
}


def verified_training_data() -> pd.DataFrame:
    """Read the training split after checking it matches the Phase 1 checksum."""
    expected = json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))["splits"]["train.csv"]
    actual = sha256(SPLIT_DIR / "train.csv")
    if actual != expected:
        raise RuntimeError("data/splits/train.csv does not match data/checksums.json")
    return read_split("train")


def summarize(folds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, f in folds.items():
        row = {"model": name}
        for m in METRICS:
            row[f"{m}_mean"] = f[f"test_{m}"].mean()
            row[f"{m}_std"] = f[f"test_{m}"].std(ddof=1)
        row["train_roc_auc_mean"] = f["train_roc_auc"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def json_safe(params: dict) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)) for k, v in params.items()}


def model_configs(models: dict, train_hash: str, n_rows: int) -> dict:
    return {
        "phase": 2,
        "data": {"split": "data/splits/train.csv", "sha256": train_hash, "rows": n_rows},
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "excluded": EXCLUDED_COLUMNS,
        },
        "preprocessing": {
            "numeric": ["SimpleImputer(strategy='median')", "StandardScaler()"],
            "categorical": [
                f"SimpleImputer(strategy='constant', fill_value='{MISSING_CATEGORY}')",
                f"OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency={RARE_CATEGORY_MIN_FREQUENCY}, sparse_output=False)",
            ],
            "fit_scope": "inside the Pipeline, refit on each cross-validation training fold",
        },
        "cross_validation": {
            "splitter": "StratifiedKFold", "n_splits": N_SPLITS, "shuffle": True, "random_state": RANDOM_SEED,
        },
        "metrics": METRICS,
        "decision_threshold": 0.5,
        "selection": {"primary": PRIMARY_METRIC, "secondary": SECONDARY_METRIC},
        "models": {
            name: {
                "estimator": type(pipe.named_steps["model"]).__name__,
                "params": json_safe(pipe.named_steps["model"].get_params()),
            }
            for name, pipe in models.items()
        },
        "environment": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__,
        },
    }


def selection_text(summary: pd.DataFrame) -> list[str]:
    s = summary.set_index("model")
    candidates = s.drop(index="DummyClassifier")
    best = candidates[f"{PRIMARY_METRIC}_mean"].idxmax()
    other = candidates.drop(index=best).index[0]
    d_auc = s.loc[best, "roc_auc_mean"] - s.loc[other, "roc_auc_mean"]
    d_ap = s.loc[best, "average_precision_mean"] - s.loc[other, "average_precision_mean"]
    std_auc = max(s.loc[best, "roc_auc_std"], s.loc[other, "roc_auc_std"])
    agrees = d_ap > 0
    f = lambda m, name: f"{s.loc[name, f'{m}_mean']:.4f}"  # noqa: E731

    lines = [
        f"**Best model: {best}** (selected on mean cross-validated ROC-AUC, checked against average precision).",
        "",
        f"- ROC-AUC: {best} {f('roc_auc', best)} vs {other} {f('roc_auc', other)} "
        f"(difference {d_auc:+.4f}; largest fold std {std_auc:.4f}, so the gap is "
        f"{d_auc / std_auc:.1f}× the fold-to-fold variation).",
        f"- Average precision: {best} {f('average_precision', best)} vs {other} {f('average_precision', other)} "
        f"(difference {d_ap:+.4f}) — " + ("**agrees** with the ROC-AUC ranking." if agrees
                                         else "**disagrees** with the ROC-AUC ranking; treat the choice as uncertain."),
        f"- Both trained models far exceed the DummyClassifier baseline (ROC-AUC {f('roc_auc', 'DummyClassifier')}, "
        f"average precision {f('average_precision', 'DummyClassifier')} = the positive-class rate).",
        f"- The baseline's accuracy is {f('accuracy', 'DummyClassifier')} while its recall, precision and F1 are 0: "
        "it never predicts >50K. This is why accuracy alone is not used for selection.",
    ]
    d_f1 = s.loc[best, "f1_mean"] - s.loc[other, "f1_mean"]
    f1_std = max(s.loc[best, "f1_std"], s.loc[other, "f1_std"])
    f1_leader, f1_trailer = (best, other) if d_f1 >= 0 else (other, best)
    lines.append(
        f"- At the 0.5 threshold, {f1_leader} has the higher F1 ({f('f1', f1_leader)} vs {f('f1', f1_trailer)}; "
        f"difference {abs(d_f1):.4f}, {'within' if abs(d_f1) <= f1_std else 'outside'} one fold std of {f1_std:.4f}). "
        f"Recall: {best} {f('recall', best)}, {other} {f('recall', other)}; precision: {best} "
        f"{f('precision', best)}, {other} {f('precision', other)}. These depend on the threshold, so they "
        "are not used for selection."
    )
    for name in candidates.index:
        gap = s.loc[name, "train_roc_auc_mean"] - s.loc[name, "roc_auc_mean"]
        lines.append(
            f"- Overfitting check, {name}: train ROC-AUC {s.loc[name, 'train_roc_auc_mean']:.4f} vs "
            f"validation {f('roc_auc', name)} (gap {gap:+.4f})."
        )
    lines += [
        "",
        "Why ROC-AUC and average precision: both use the predicted probabilities and do not depend on the "
        "0.5 decision threshold. ROC-AUC measures how well the model ranks >50K above <=50K; average precision "
        "focuses on the positive (minority) class, which matters with about 24% positives. The decision "
        "threshold will be chosen from out-of-fold training predictions in a later phase, never on the holdout.",
        "",
        "Caveat: all models use default hyperparameters in this phase. The RandomForest's large gap between "
        "training and validation ROC-AUC shows it overfits with unlimited tree depth, so this comparison is "
        "between untuned models; tuning (inside cross-validation) may change the ranking.",
    ]
    return lines


def main() -> None:
    df = verified_training_data()  # training split ONLY; the holdout is never read in this phase
    X, y = split_features_target(df)
    models = candidate_models()

    folds = {}
    for name, pipeline in models.items():
        folds[name] = cross_validate_model(pipeline, X, y, cv=make_cv(), n_jobs=-1)
        print(f"{name}: ROC-AUC {folds[name]['test_roc_auc'].mean():.4f}")

    summary = summarize(folds)
    REPORT_DIR.mkdir(exist_ok=True)
    CONFIG_DIR.mkdir(exist_ok=True)
    summary.to_csv(REPORT_DIR / "phase2_model_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    # Timing columns are left out so the saved results are identical on every run.
    pd.concat([f.drop(columns="fit_time").assign(model=n) for n, f in folds.items()]).to_csv(
        REPORT_DIR / "phase2_cv_folds.csv", index=False, float_format="%.6f", lineterminator="\n")

    train_hash = sha256(SPLIT_DIR / "train.csv")
    (CONFIG_DIR / "phase2_model_configs.json").write_text(
        json.dumps(model_configs(models, train_hash, len(df)), indent=2) + "\n", encoding="utf-8")

    headers = ["Model"] + [METRIC_NAMES[m] for m in METRICS]
    table = ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * len(METRICS)]
    for _, row in summary.iterrows():
        cells = [f"{row[f'{m}_mean']:.4f} ± {row[f'{m}_std']:.4f}" for m in METRICS]
        table.append(f"| {row['model']} | " + " | ".join(cells) + " |")

    lines = [
        "# Phase 2: Model Comparison — Stratified 5-Fold Cross-Validation",
        "",
        f"Data: `data/splits/train.csv` only ({len(df):,} rows, SHA-256 `{train_hash[:16]}…` verified against "
        "`data/checksums.json`). The holdout split was **not** read or evaluated.",
        "",
        f"Cross-validation: `StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_SEED})`. "
        "Every model uses the same preprocessing Pipeline, refit on each training fold. Values are "
        "mean ± standard deviation across the 5 validation folds. Precision, recall and F1 use the 0.5 threshold.",
        "",
        *table,
        "",
        "## Model selection",
        "",
        *selection_text(summary),
        "",
        "Per-fold scores: `reports/phase2_cv_folds.csv`. Configurations: `configs/phase2_model_configs.json`.",
        "",
    ]
    (REPORT_DIR / "phase2_model_comparison.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("Wrote reports/phase2_model_comparison.md, .csv, phase2_cv_folds.csv, configs/phase2_model_configs.json")


if __name__ == "__main__":
    main()
