"""Skill leakage-auditing-reporting: independent, mechanical leakage and reproducibility audit.

Does not trust earlier reports: it re-derives results from code and data, using sklearn directly
and its own duplicate grouping (row hashes) rather than the project's helpers where possible.

--stage pre-holdout (before the one authorized holdout read):
  checksums (holdout only hashed); static scan (read_split calls, who names the holdout file, direct
  .fit calls); read_split refuses the holdout; Pipeline(ColumnTransformer) structure; excluded columns
  and group ids absent from model input; grouped folds (no duplicate group crosses folds, no silent
  fallback to ungrouped CV); fold-only preprocessing fits (spy step); shuffled-target control;
  independent recomputation of every grouped-CV metric; selection rule; OOF predictions and threshold
  re-derived; metric function cross-checked against sklearn; holdout not yet accessed.
--stage post-holdout (after it): all of the above except "not yet accessed", plus exactly one logged
  access authorized by a GO verdict; recorded = observed = current holdout checksum; config, source
  code and refit model fingerprint unchanged since the access; every reported metric, confusion
  matrix, bootstrap CI and subgroup result recomputed from the saved predictions; a second access
  is refused.

Usage (from the project root):
  .venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py --stage pre-holdout
Output: reports/phase4/leakage_audit_<stage>.json and .md
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import RANDOM_SEED  # noqa: E402
from adult_income.data import ATTRIBUTE_COLUMNS, SPLIT_DIR, read_split, sha256  # noqa: E402
from adult_income.evaluation import bootstrap_ci, classification_metrics  # noqa: E402
from adult_income.features import EXCLUDED_COLUMNS, MODEL_FEATURES, build_preprocessor, split_features_target  # noqa: E402
from adult_income.holdout import (  # noqa: E402
    HoldoutPaths, critic_verdict, evaluate_once, fit_final_pipeline, model_fingerprint, read_log, source_fingerprint,
)
from adult_income.models import FINAL_METRICS, FINAL_SCORING, candidate_models, cross_validate_model, make_grouped_cv  # noqa: E402
from adult_income.skill_tools import OUTPUT_DIR, checksum_status, recorded_checksums, write_result  # noqa: E402
from adult_income.split import duplicate_group_ids  # noqa: E402

SKILL = "leakage-auditing-reporting"
# Files allowed to name the holdout file: Phase 1 split creation, the controlled one-time
# evaluation module, and this auditor (which must contain the strings it searches for).
HOLDOUT_NAME_ALLOWED = {"prepare_data.py", "holdout.py", "audit_leakage.py"}
# The only direct .fit allowed in src/: the final model fit on the complete training split.
FIT_ALLOWED_IN_SRC = {"src/adult_income/holdout.py"}
CV = dict(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
PATHS = HoldoutPaths()


class FitSpy(BaseEstimator, TransformerMixin):
    """Pass-through step that records the row index of every dataset it is fit on."""

    seen: list = []

    def fit(self, X, y=None):
        FitSpy.seen.append(set(X.index))
        return self

    def transform(self, X):
        return X


def static_scan() -> dict:
    files = sorted(list((ROOT / "src/adult_income").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
                   + list((ROOT / ".claude/skills").glob("*/scripts/*.py")))
    reads, holdout_refs, fit_calls = [], [], []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                fname = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if fname == "read_split":
                    arg = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else "<dynamic>"
                    reads.append({"file": rel, "line": node.lineno, "split": arg})
                if fname in ("fit", "fit_transform", "fit_predict"):
                    fit_calls.append({"file": rel, "line": node.lineno, "call": fname})
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                    node.value == "holdout" or "holdout.csv" in node.value):
                if path.name not in HOLDOUT_NAME_ALLOWED:
                    holdout_refs.append({"file": rel, "line": node.lineno, "value": node.value[:60]})
    # Tests are listed for disclosure (manual review), not failed.
    test_refs = []
    for path in sorted((ROOT / "tests").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "holdout.csv" in node.value:
                test_refs.append({"file": path.relative_to(ROOT).as_posix(), "line": node.lineno})
    return {
        "files_scanned": len(files),
        "read_split_calls": reads,
        # The auditor's own read_split("holdout") is the guard test (it must raise PermissionError).
        "non_train_reads": [r for r in reads if r["split"] != "train" and not r["file"].endswith("audit_leakage.py")],
        "holdout_file_named_outside_allowed_files": holdout_refs,
        "holdout_references_in_tests_for_disclosure": test_refs,
        "direct_fit_calls_for_review": fit_calls,
        "direct_fit_calls_in_src_not_allowed": [c for c in fit_calls if c["file"].startswith("src/")
                                                and c["file"] not in FIT_ALLOWED_IN_SRC],
    }


def independent_groups(df: pd.DataFrame) -> pd.Series:
    """Duplicate groups from row hashes of the 14 original attributes (not the project helper)."""
    keys = pd.util.hash_pandas_object(df[ATTRIBUTE_COLUMNS].astype(str), index=False)
    return pd.Series(pd.factorize(keys)[0], index=df.index)


def sk_metrics(y_true, y_score, threshold) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, y_pred), "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0), "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_score), "average_precision": average_precision_score(y_true, y_score),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def same_metrics(a: dict, b: dict, tol: float) -> bool:
    return all(abs(a[m] - b[m]) <= tol for m in FINAL_METRICS) and a["confusion_matrix"] == b["confusion_matrix"]


def training_side(checks: dict, details: dict) -> None:
    df = read_split("train")
    X, y = split_features_target(df)
    groups = independent_groups(df)
    models = candidate_models()
    config = json.loads(PATHS.config.read_text(encoding="utf-8"))

    checks["all_models_are_pipeline_with_columntransformer_first"] = all(
        isinstance(p, Pipeline) and isinstance(p.steps[0][1], ColumnTransformer) for p in models.values())
    names = build_preprocessor().fit(X, y).get_feature_names_out()  # training split only, for names
    checks["model_input_is_exactly_the_10_features"] = list(X.columns) == MODEL_FEATURES
    checks["no_excluded_column_or_group_id_in_model_input"] = set(X.columns).isdisjoint(
        set(EXCLUDED_COLUMNS) | {"group", "group_id"}) and not any(
        n.split("__", 1)[1].startswith(f"{c}_") or n.split("__", 1)[1] == c for n in names for c in EXCLUDED_COLUMNS)

    # Grouped folds: independent grouping, sklearn splitter directly.
    project_groups = duplicate_group_ids(df)
    pairs = pd.DataFrame({"project": project_groups, "independent": groups}).drop_duplicates()
    checks["project_groups_equal_independent_groups"] = len(pairs) == project_groups.nunique() == groups.nunique()
    # Same partition, but StratifiedGroupKFold(shuffle=True) assigns folds by group label, so the fold
    # reproduction below uses the project's labels (verified equivalent above) with sklearn directly.
    groups = project_groups
    cv = StratifiedGroupKFold(**CV)
    folds = list(cv.split(X, y, groups))
    crossing = [len(set(groups.iloc[tr]) & set(groups.iloc[va])) for tr, va in folds]
    details["groups_crossing_per_fold"] = crossing
    details["fold_validation_positive_rates"] = [round(float(y.iloc[va].mean()), 4) for _, va in folds]
    checks["no_duplicate_group_crosses_cv_folds"] = sum(crossing) == 0
    splitter = make_grouped_cv()
    checks["final_workflow_uses_stratified_group_kfold_5_seed_42"] = (
        isinstance(splitter, StratifiedGroupKFold) and splitter.n_splits == 5 and splitter.shuffle
        and splitter.random_state == RANDOM_SEED and config["cross_validation"]["splitter"] == "StratifiedGroupKFold")
    try:
        cross_validate_model(models["DummyClassifier"], X, y, cv=make_grouped_cv())
        refused = False
    except ValueError:
        refused = True
    checks["grouped_cv_without_groups_is_refused"] = refused

    FitSpy.seen = []
    spy = Pipeline([("spy", FitSpy()), ("preprocess", build_preprocessor()),
                    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))])
    cross_validate(spy, X, y, groups=groups, cv=cv, scoring="roc_auc")
    checks["preprocessing_fit_only_on_training_folds"] = FitSpy.seen == [set(X.index[tr]) for tr, _ in folds]
    details["fold_fit_rows"] = [len(s) for s in FitSpy.seen]

    rng = np.random.default_rng(RANDOM_SEED)
    y_shuffled = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    auc = cross_validate(models["LogisticRegression"], X, y_shuffled, groups=groups, cv=cv, scoring="roc_auc")["test_score"]
    details["shuffled_target_roc_auc_mean"] = round(float(auc.mean()), 4)
    checks["shuffled_target_falls_to_chance"] = bool(abs(auc.mean() - 0.5) < 0.03)

    reported = pd.read_csv(ROOT / "reports/phase4_model_comparison.csv").set_index("model")
    worst, recomputed = 0.0, {}
    for name, pipe in models.items():
        res = cross_validate(pipe, X, y, groups=groups, cv=cv, scoring=FINAL_SCORING, n_jobs=-1)
        recomputed[name] = {m: round(float(res[f"test_{m}"].mean()), 6) for m in FINAL_METRICS}
        for m in FINAL_METRICS:
            worst = max(worst, abs(res[f"test_{m}"].mean() - reported.loc[name, f"{m}_mean"]),
                        abs(res[f"test_{m}"].std(ddof=1) - reported.loc[name, f"{m}_std"]))
    details["independently_recomputed_grouped_cv_means"] = recomputed
    details["max_abs_difference_vs_reported"] = float(worst)
    checks["all_seven_metrics_reported_with_mean_and_std"] = all(
        f"{m}_{s}" in reported for m in FINAL_METRICS for s in ("mean", "std"))
    checks["reported_grouped_cv_metrics_reproduce_independently"] = bool(worst < 1e-6)

    trained = reported.drop(index="DummyClassifier")
    best = trained["roc_auc_mean"].idxmax()
    checks["baseline_included_and_beaten"] = bool(
        "DummyClassifier" in reported.index and all(
            reported.loc[best, f"{m}_mean"] > reported.loc["DummyClassifier", f"{m}_mean"]
            for m in ("roc_auc", "average_precision", "balanced_accuracy", "f1")))
    checks["selected_model_follows_rule_on_training_cv"] = config["selected_model"] == best
    details["selected_model"] = config["selected_model"]

    oof = pd.read_csv(ROOT / "reports/phase4_oof_predictions.csv")
    scores = cross_val_predict(models[best], X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    checks["oof_predictions_cover_training_rows_only"] = (
        oof["row_id"].tolist() == df["row_id"].tolist() and oof["y_true"].tolist() == y.tolist())
    details["oof_max_abs_difference"] = float(np.abs(oof["y_score"].to_numpy() - scores).max())
    checks["oof_predictions_reproduce_independently"] = details["oof_max_abs_difference"] < 1e-9
    grid = np.arange(1, 100) / 100
    f1s = np.array([f1_score(oof["y_true"], (oof["y_score"] >= t).astype(int)) for t in grid])
    tied = grid[np.isclose(f1s, f1s.max(), rtol=0, atol=1e-12)]
    rederived = float(tied[np.argmin(np.abs(tied - 0.5))])
    details["threshold_config"], details["threshold_rederived"] = config["decision_threshold"], rederived
    checks["threshold_rederived_from_training_oof_only"] = (
        rederived == config["decision_threshold"] and config["threshold_selection"]["source"] == "reports/phase4_oof_predictions.csv")
    checks["metric_function_matches_sklearn"] = same_metrics(
        classification_metrics(oof["y_true"], oof["y_score"], rederived), sk_metrics(oof["y_true"], oof["y_score"], rederived), 1e-12)


def post_holdout(checks: dict, details: dict) -> None:
    log = read_log(PATHS.log)
    details["access_log"] = log
    checks["exactly_one_logged_holdout_access"] = len(log) == 1 and log[0]["status"] == "predictions saved"
    if not log:
        return
    e = log[0]
    recorded = recorded_checksums()["splits"]["holdout.csv"]
    current = sha256(PATHS.holdout)
    checks["holdout_checksum_recorded_equals_observed_equals_current"] = (
        e["recorded_sha256"] == recorded == e["observed_sha256"] == current)
    checks["access_authorized_by_critic_go"] = (
        e["authorized_by"]["verdict"] == "GO" and critic_verdict(PATHS.approval) == "GO"
        and sha256(PATHS.approval) == e["authorized_by"]["sha256"])
    config = json.loads(PATHS.config.read_text(encoding="utf-8"))
    checks["final_config_unchanged_since_access"] = sha256(PATHS.config) == e["config_sha256"]
    checks["model_and_threshold_unchanged_since_access"] = (
        config["selected_model"] == e["selected_model"] and config["decision_threshold"] == e["decision_threshold"])
    changed = sorted(k for k, v in source_fingerprint().items() if e["source_sha256"].get(k) != v)
    details["source_files_changed_since_access"] = changed
    checks["source_code_unchanged_since_access"] = not changed and set(source_fingerprint()) == set(e["source_sha256"])
    pipe, X_train = fit_final_pipeline(config, read_split("train"))
    checks["refit_model_matches_logged_fingerprint"] = model_fingerprint(pipe, X_train) == e["model_fingerprint_sha256"]

    pred = pd.read_csv(PATHS.predictions)
    t = e["decision_threshold"]
    checks["predictions_unchanged_since_access"] = sha256(PATHS.predictions) == e["predictions_sha256"]
    checks["predictions_cover_holdout_rows_once"] = (
        len(pred) == e["rows"] == recorded_checksums()["row_counts"]["holdout"] and pred["row_id"].is_unique
        and set(pred["row_id"]).isdisjoint(read_split("train")["row_id"]))
    checks["saved_labels_use_the_frozen_threshold"] = bool((pred["y_pred"] == (pred["y_score"] >= t).astype(int)).all())
    reported = json.loads(PATHS.metrics.read_text(encoding="utf-8"))
    recomputed = sk_metrics(pred["y_true"], pred["y_score"], t)
    details["holdout_metrics_recomputed"] = recomputed
    checks["reported_holdout_metrics_recompute_from_saved_predictions"] = same_metrics(
        {**reported["metrics"], "confusion_matrix": reported["confusion_matrix"]}, recomputed, 1e-12)
    checks["bootstrap_cis_recompute_from_saved_predictions"] = bootstrap_ci(
        pred["y_true"], pred["y_score"], t, n_boot=reported["bootstrap"]["resamples"]) == reported["bootstrap_ci_95"]
    sub = pd.read_csv(PATHS.subgroups)
    pred = pred.assign(age_band=pd.cut(pred["age"], bins=[16, 24, 34, 44, 54, 64, 200],
                                       labels=["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str))
    ok = len(sub) > 0
    for r in sub.itertuples():
        part = pred[pred[r.attribute].astype(str) == str(r.group)]
        y_p = (part["y_score"] >= t).astype(int)
        expected = {"accuracy": accuracy_score(part["y_true"], y_p), "f1": f1_score(part["y_true"], y_p, zero_division=0),
                    "precision": precision_score(part["y_true"], y_p, zero_division=0),
                    "recall": recall_score(part["y_true"], y_p, zero_division=0),
                    "roc_auc": roc_auc_score(part["y_true"], part["y_score"]) if part["y_true"].nunique() == 2 else np.nan}
        ok &= len(part) == r.n and all(abs(v - getattr(r, k)) < 1e-6 if not np.isnan(v) else np.isnan(getattr(r, k))
                                       for k, v in expected.items())
    checks["subgroup_results_recompute_from_saved_predictions"] = bool(ok)
    checks["subgroups_cover_sex_race_age_band"] = set(sub["attribute"]) == {"sex", "race", "age_band"}
    try:
        evaluate_once(PATHS)
        refused = False
    except PermissionError:
        refused = True
    checks["second_holdout_access_is_refused"] = refused


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pre-holdout", "post-holdout"], required=True)
    stage = parser.parse_args().stage
    checks, details = {}, {"stage": stage}

    sums = checksum_status()  # the holdout file is hashed only
    details["checksums"] = sums
    checks["data_checksums_unchanged"] = bool(all(sums.values()))
    scan = static_scan()
    details["static_scan"] = scan
    checks["code_reads_only_training_split"] = not scan["non_train_reads"]
    checks["holdout_file_named_only_by_split_creation_and_controlled_evaluation"] = not scan["holdout_file_named_outside_allowed_files"]
    checks["no_unapproved_direct_fit_calls_in_src"] = not scan["direct_fit_calls_in_src_not_allowed"]
    try:
        read_split("holdout")
        guarded = False
    except PermissionError:
        guarded = True
    checks["read_split_refuses_the_holdout"] = guarded

    training_side(checks, details)
    if stage == "pre-holdout":
        checks["holdout_not_yet_accessed"] = not PATHS.log.exists() and not PATHS.predictions.exists()
    else:
        post_holdout(checks, details)

    failed = [k for k, v in checks.items() if not v]
    verdict = "go" if not failed else "fix-first"
    payload = {"stage": stage, "verdict": verdict, "failed_checks": failed, "checks": checks, "details": details}
    name = f"leakage_audit_{stage.replace('-', '_')}"
    write_result(SKILL, Path(__file__).name, f"{name}.json", payload)
    lines = [f"# Mechanical leakage audit, stage {stage} (script output)", "",
             "Produced by `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py`.", "",
             f"**Mechanical verdict: {verdict}** ({len(checks) - len(failed)} of {len(checks)} checks pass)", "",
             "| Check | Result |", "|---|---|"]
    lines += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in checks.items()]
    lines += ["", f"- Groups crossing CV folds (per fold): {details['groups_crossing_per_fold']}",
              f"- Shuffled-target grouped-CV ROC-AUC: {details['shuffled_target_roc_auc_mean']}",
              f"- Max |difference|, recomputed vs reported grouped-CV metrics: {details['max_abs_difference_vs_reported']:.2e}",
              f"- OOF predictions max |difference| vs independent recomputation: {details['oof_max_abs_difference']:.2e}",
              f"- Threshold: config {details['threshold_config']}, re-derived {details['threshold_rederived']}",
              "- Direct fit calls for manual review: "
              + ", ".join(f"`{c['file']}:{c['line']}`" for c in scan["direct_fit_calls_for_review"]),
              "- Holdout file named in tests (disclosure; hashing/guard tests only): "
              + (", ".join(f"`{r['file']}:{r['line']}`" for r in scan["holdout_references_in_tests_for_disclosure"]) or "none")]
    if stage == "post-holdout":
        lines.append(f"- Source files changed since the holdout access: {details.get('source_files_changed_since_access') or 'none'}")
    (OUTPUT_DIR / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"stage {stage}: verdict {verdict}; failed: {failed}")


if __name__ == "__main__":
    main()
