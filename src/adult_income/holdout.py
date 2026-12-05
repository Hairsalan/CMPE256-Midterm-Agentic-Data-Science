"""Controlled, one-time holdout evaluation: the ONLY code allowed to open data/splits/holdout.csv.

evaluate_once():
  1. refuses if the access log already records an access (one authorized access, ever);
  2. refuses unless the critic's pre-holdout review ends with `VERDICT: GO`;
  3. loads the frozen final config (model + threshold chosen on training data only) and fits the
     selected pipeline on the complete training split BEFORE touching the holdout;
  4. reads the holdout bytes once, records recorded vs observed SHA-256 in the access log,
     predicts, and saves the predictions;
  5. computes every metric, the confusion matrix, bootstrap CIs and subgroup results from the
     SAVED predictions file (report_from_saved_predictions), which never reopens the holdout.
Nothing here tunes the model or the threshold.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from adult_income.data import CHECKSUM_FILE, PROJECT_ROOT, SPLIT_DIR, parse_split_csv, sha256
from adult_income.evaluation import (
    EVAL_METRICS, N_BOOTSTRAP, bootstrap_ci, classification_metrics, predict_at, subgroup_table,
)
from adult_income.features import split_features_target
from adult_income.models import candidate_models
from adult_income.train import json_safe, verified_training_data

REPORTS = PROJECT_ROOT / "reports"
PHASE4_DIR = REPORTS / "phase4"
VERDICT_PATTERN = re.compile(r"^\**VERDICT:\s*(GO|FIX-FIRST|STOP)\**\s*$", re.IGNORECASE)
NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision",
         "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "Average precision"}


@dataclass(frozen=True)
class HoldoutPaths:
    holdout: Path = SPLIT_DIR / "holdout.csv"
    approval: Path = PHASE4_DIR / "04_critic_pre_holdout.md"
    log: Path = PHASE4_DIR / "holdout_access_log.json"
    config: Path = PROJECT_ROOT / "configs" / "phase4_final_model.json"
    predictions: Path = REPORTS / "phase4_holdout_predictions.csv"
    metrics: Path = REPORTS / "phase4_holdout_metrics.json"
    subgroups: Path = REPORTS / "phase4_holdout_subgroups.csv"
    report: Path = REPORTS / "phase4_holdout_evaluation.md"
    oof: Path = REPORTS / "phase4_oof_predictions.csv"


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name


def critic_verdict(path: Path) -> str | None:
    """The last `VERDICT: GO|FIX-FIRST|STOP` line of a saved critic review, upper-cased."""
    if not Path(path).exists():
        return None
    found = [VERDICT_PATTERN.match(line.strip()) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    found = [m.group(1).upper() for m in found if m]
    return found[-1] if found else None


def source_fingerprint() -> dict:
    return {rel(p): sha256(p) for p in sorted((PROJECT_ROOT / "src" / "adult_income").glob("*.py"))}


def model_fingerprint(pipeline, X: pd.DataFrame) -> str:
    """SHA-256 of the fitted model's training-set scores (lets an auditor confirm the model without the holdout)."""
    return hashlib.sha256(np.round(pipeline.predict_proba(X)[:, 1], 10).tobytes()).hexdigest()


def read_log(path: Path) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []


def write_log(path: Path, entries: list) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8", newline="\n")


def fit_final_pipeline(config: dict, train_df: pd.DataFrame):
    name = config["selected_model"]
    pipe = candidate_models()[name]
    if json_safe(pipe.named_steps["model"].get_params()) != config["params"]:
        raise RuntimeError("model parameters differ from the frozen final config")
    X, y = split_features_target(train_df)
    pipe.fit(X, y)  # complete training split; the holdout is not involved
    return pipe, X


def evaluate_once(paths: HoldoutPaths = HoldoutPaths(), train_df: pd.DataFrame | None = None,
                  recorded_sha256: str | None = None, n_boot: int = N_BOOTSTRAP) -> dict:
    if read_log(paths.log):
        raise PermissionError(f"the holdout was already accessed (see {rel(paths.log)}); it cannot be read again")
    verdict = critic_verdict(paths.approval)
    if verdict != "GO":
        raise PermissionError(f"critic pre-holdout verdict is {verdict!r}, not GO ({rel(paths.approval)})")

    config = json.loads(paths.config.read_text(encoding="utf-8"))
    threshold = float(config["decision_threshold"])
    train_df = verified_training_data() if train_df is None else train_df
    pipe, X_train = fit_final_pipeline(config, train_df)
    recorded = recorded_sha256 or json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))["splits"]["holdout.csv"]

    # ---- the single authorized read of the holdout file -------------------------------------
    raw = paths.holdout.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    entry = {
        "access_number": 1,
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout_file": rel(paths.holdout),
        "recorded_sha256": recorded, "observed_sha256": observed, "checksum_match": observed == recorded,
        "authorized_by": {"file": rel(paths.approval), "sha256": sha256(paths.approval), "verdict": verdict},
        "config_file": rel(paths.config), "config_sha256": sha256(paths.config),
        "selected_model": config["selected_model"], "decision_threshold": threshold,
        "train_rows": len(train_df), "model_fingerprint_sha256": model_fingerprint(pipe, X_train),
        "source_sha256": source_fingerprint(),
        "status": "read",
    }
    write_log(paths.log, [entry])  # logged before the data is used
    if observed != recorded:
        entry["status"] = "aborted: holdout checksum mismatch"
        write_log(paths.log, [entry])
        raise RuntimeError("holdout checksum does not match data/checksums.json")

    holdout = parse_split_csv(io.BytesIO(raw))
    X_hold, y_hold = split_features_target(holdout)
    scores = pipe.predict_proba(X_hold)[:, 1]
    pred = pd.DataFrame({"row_id": holdout["row_id"].to_numpy(), "y_true": y_hold.to_numpy(), "y_score": scores,
                         "y_pred": predict_at(scores, threshold), "sex": holdout["sex"].to_numpy(),
                         "race": holdout["race"].to_numpy(), "age": holdout["age"].to_numpy()})
    pred.to_csv(paths.predictions, index=False, lineterminator="\n")  # default float format round-trips exactly
    del raw, holdout, X_hold
    entry.update({"rows": len(pred), "positives": int(pred["y_true"].sum()),
                  "predictions_file": rel(paths.predictions), "predictions_sha256": sha256(paths.predictions),
                  "status": "predictions saved"})
    write_log(paths.log, [entry])
    return report_from_saved_predictions(paths, n_boot=n_boot)


def report_from_saved_predictions(paths: HoldoutPaths = HoldoutPaths(), n_boot: int = N_BOOTSTRAP) -> dict:
    """All holdout results from the saved predictions file. Never opens the holdout."""
    log = read_log(paths.log)
    if len(log) != 1:
        raise RuntimeError("expected exactly one logged holdout access")
    entry = log[0]
    if sha256(paths.predictions) != entry["predictions_sha256"]:
        raise RuntimeError("saved predictions differ from the ones logged at the holdout access")
    config = json.loads(paths.config.read_text(encoding="utf-8"))
    threshold = float(entry["decision_threshold"])
    if float(config["decision_threshold"]) != threshold or config["selected_model"] != entry["selected_model"]:
        raise RuntimeError("final config changed after the holdout access")

    pred = pd.read_csv(paths.predictions)
    overall = classification_metrics(pred["y_true"], pred["y_score"], threshold)
    ci = bootstrap_ci(pred["y_true"], pred["y_score"], threshold, n_boot=n_boot)
    subgroups = subgroup_table(pred, threshold)
    subgroups.to_csv(paths.subgroups, index=False, float_format="%.6f", lineterminator="\n")
    results = {
        "selected_model": entry["selected_model"], "decision_threshold": threshold,
        "predictions_file": rel(paths.predictions), "predictions_sha256": entry["predictions_sha256"],
        "rows": len(pred), "positives": int(pred["y_true"].sum()),
        "metrics": {m: overall[m] for m in EVAL_METRICS}, "confusion_matrix": overall["confusion_matrix"],
        "bootstrap_ci_95": ci, "bootstrap": {"resamples": n_boot, "method": "percentile, rows resampled with replacement",
                                             "random_state": 42},
        "subgroups_file": rel(paths.subgroups),
    }
    paths.metrics.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_markdown(paths, entry, results, subgroups)
    return results


def write_markdown(paths: HoldoutPaths, entry: dict, results: dict, subgroups: pd.DataFrame) -> None:
    m, ci, cm, t = results["metrics"], results["bootstrap_ci_95"], results["confusion_matrix"], results["decision_threshold"]
    oof = None
    if paths.oof.exists():
        o = pd.read_csv(paths.oof)
        oof = classification_metrics(o["y_true"], o["y_score"], t)
    lines = [
        "# Phase 4: Final Holdout Evaluation (single authorized access)",
        "",
        f"Model: **{results['selected_model']}** fit on the complete training split ({entry['train_rows']:,} rows). "
        f"Decision threshold: **{t:.2f}**, selected from grouped out-of-fold training predictions before the "
        "holdout was opened. Nothing was tuned on the holdout.",
        "",
        f"- Holdout access: exactly one, at {entry['accessed_at_utc']}, authorized by `{entry['authorized_by']['file']}` "
        f"(verdict {entry['authorized_by']['verdict']}). Log: `{rel(paths.log)}`.",
        f"- Holdout SHA-256 recorded `{entry['recorded_sha256']}`, observed `{entry['observed_sha256']}` "
        f"({'match' if entry['checksum_match'] else 'MISMATCH'}).",
        f"- Rows {results['rows']:,}; >50K {results['positives']:,}. All numbers below are computed from the saved "
        f"predictions `{results['predictions_file']}` (SHA-256 `{results['predictions_sha256'][:16]}…`).",
        "",
        "## Metrics",
        "",
        "| Metric | Holdout | 95% bootstrap CI | Training OOF (same threshold) |",
        "|---|---:|---:|---:|",
        *[f"| {NAMES[k]} | {m[k]:.4f} | {ci[k]['low']:.4f} – {ci[k]['high']:.4f} | "
          + (f"{oof[k]:.4f}" if oof else "n/a") + " |" for k in EVAL_METRICS],
        "",
        f"Bootstrap: {results['bootstrap']['resamples']} resamples of the saved predictions (percentile, seed 42).",
        "",
        "## Confusion matrix",
        "",
        "| | Predicted <=50K | Predicted >50K |",
        "|---|---:|---:|",
        f"| **Actual <=50K** | {cm['tn']:,} (TN) | {cm['fp']:,} (FP) |",
        f"| **Actual >50K** | {cm['fn']:,} (FN) | {cm['tp']:,} (TP) |",
        "",
        f"## Subgroup results (same threshold {t:.2f})",
        "",
        "`sex` and `race` are not model features; they are used here only for evaluation. Groups with fewer than "
        "100 holdout rows are marked * and their estimates are unstable.",
        "",
        "| Attribute | Group | n | >50K | Base rate | Selection rate | Precision | Recall (TPR) | FPR | F1 | ROC-AUC | Balanced acc. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    f = lambda v: "n/a" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    for r in subgroups.itertuples():
        lines.append(f"| {r.attribute} | {r.group}{' *' if r.small_group else ''} | {r.n:,} | {r.positives:,} | "
                     f"{f(r.base_rate)} | {f(r.selection_rate)} | {f(r.precision)} | {f(r.recall)} | "
                     f"{f(r.false_positive_rate)} | {f(r.f1)} | {f(r.roc_auc)} | {f(r.balanced_accuracy)} |")
    lines += ["", f"Machine-readable results: `{rel(paths.metrics)}`, `{rel(paths.subgroups)}`.", ""]
    paths.report.write_text("\n".join(lines), encoding="utf-8", newline="\n")
