"""Skill leakage-auditing-reporting: independent, mechanical leakage and reproducibility audit.

Does not trust earlier reports: it re-derives everything from code and data.
  1. Checksums of raw data and both splits (the holdout is only hashed, never parsed).
  2. Static scan of project code: which split each read_split() call loads, direct .fit calls.
  3. Pipeline structure: every model is Pipeline(ColumnTransformer -> estimator), no excluded column reaches the model.
  4. Fold-only fitting: a spy step proves preprocessing is fit only on each training fold's rows.
  5. Shuffled-target control: with permuted labels, CV ROC-AUC must fall to chance (~0.5).
  6. Independent recomputation of every reported CV metric with sklearn.cross_validate directly.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py
Output: reports/phase3/leakage_audit.json and reports/phase3/leakage_audit.md
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import RANDOM_SEED  # noqa: E402
from adult_income.data import read_split  # noqa: E402
from adult_income.features import EXCLUDED_COLUMNS, build_preprocessor, split_features_target  # noqa: E402
from adult_income.models import METRICS, SCORING, candidate_models  # noqa: E402
from adult_income.skill_tools import PHASE3_DIR, checksum_status, write_result  # noqa: E402

SKILL = "leakage-auditing-reporting"
# Files allowed to name the holdout: Phase 1 code that creates the split, and this auditor,
# which must contain the strings it searches for.
HOLDOUT_NAME_ALLOWED = {"prepare_data.py", "audit_leakage.py"}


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
    # Tests are scanned separately: Phase 1 split-integrity tests read the holdout by design
    # (sizes, disjointness, grouping; no fit/predict/score). They are disclosed, not failed.
    test_refs = []
    for path in sorted((ROOT / "tests").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            is_read = (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "read_split"
                       and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "holdout")
            is_name = isinstance(node, ast.Constant) and isinstance(node.value, str) and "holdout.csv" in node.value
            if is_read or is_name:
                test_refs.append({"file": path.relative_to(ROOT).as_posix(), "line": node.lineno,
                                  "kind": "read_split('holdout')" if is_read else "holdout.csv path"})
    return {
        "files_scanned": len(files),
        "holdout_references_in_tests_for_disclosure": test_refs,
        "read_split_calls": reads,
        "non_train_reads": [r for r in reads if r["split"] != "train"],
        "holdout_references_outside_split_creation": holdout_refs,
        "direct_fit_calls_for_review": fit_calls,
        "direct_fit_calls_in_src": [c for c in fit_calls if c["file"].startswith("src/")],
    }


def main() -> None:
    checks, details = {}, {}

    sums = checksum_status()
    details["checksums"] = sums
    checks["checksums_unchanged"] = bool(all(sums.values()))

    scan = static_scan()
    details["static_scan"] = scan
    checks["code_reads_only_training_split"] = not scan["non_train_reads"]
    checks["no_holdout_references_in_analysis_code"] = not scan["holdout_references_outside_split_creation"]
    checks["no_direct_fit_calls_in_src"] = not scan["direct_fit_calls_in_src"]

    df = read_split("train")
    X, y = split_features_target(df)
    models = candidate_models()
    feature_names = build_preprocessor().fit(X, y).get_feature_names_out()
    checks["all_models_are_pipeline_with_columntransformer_first"] = all(
        isinstance(p, Pipeline) and isinstance(p.steps[0][1], ColumnTransformer) for p in models.values())
    checks["no_excluded_column_in_model_input"] = set(X.columns).isdisjoint(EXCLUDED_COLUMNS) and not any(
        n.split("__", 1)[1].startswith(f"{c}_") or n.split("__", 1)[1] == c
        for n in feature_names for c in EXCLUDED_COLUMNS)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    FitSpy.seen = []
    spy = Pipeline([("spy", FitSpy()), ("preprocess", build_preprocessor()),
                    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))])
    cross_validate(spy, X, y, cv=cv, scoring="roc_auc")
    expected = [set(X.index[tr]) for tr, _ in cv.split(X, y)]
    checks["preprocessing_fit_only_on_training_folds"] = bool(FitSpy.seen == expected)
    details["fold_fit_rows"] = [len(s) for s in FitSpy.seen]

    rng = np.random.default_rng(RANDOM_SEED)
    y_shuffled = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    shuffled_auc = cross_validate(models["LogisticRegression"], X, y_shuffled, cv=cv, scoring="roc_auc")["test_score"]
    details["shuffled_target_roc_auc_mean"] = round(float(shuffled_auc.mean()), 4)
    checks["shuffled_target_falls_to_chance"] = bool(abs(shuffled_auc.mean() - 0.5) < 0.03)

    reported = pd.read_csv(ROOT / "reports/phase2_model_comparison.csv").set_index("model")
    recomputed, worst = {}, 0.0
    for name, pipe in models.items():
        res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        recomputed[name] = {m: round(float(res[f"test_{m}"].mean()), 6) for m in METRICS}
        for m in METRICS:
            worst = max(worst, abs(res[f"test_{m}"].mean() - reported.loc[name, f"{m}_mean"]))
            worst = max(worst, abs(res[f"test_{m}"].std(ddof=1) - reported.loc[name, f"{m}_std"]))
    details["independently_recomputed_cv_means"] = recomputed
    details["max_abs_difference_vs_reported"] = float(worst)
    checks["reported_metrics_reproduce_independently"] = bool(worst < 1e-6)

    best = reported.drop(index="DummyClassifier")["roc_auc_mean"].idxmax()
    checks["selected_model_beats_baseline"] = bool(
        reported.loc[best, "roc_auc_mean"] > reported.loc["DummyClassifier", "roc_auc_mean"]
        and reported.loc[best, "average_precision_mean"] > reported.loc["DummyClassifier", "average_precision_mean"])

    warnings = []
    if scan["direct_fit_calls_for_review"]:
        warnings.append("Direct .fit calls exist outside src/ (skill scripts); review that each fits on a "
                        "training fold or training split only.")
    failed = [k for k, v in checks.items() if not v]
    verdict = "go" if not failed else "fix-first"
    payload = {"verdict": verdict, "failed_checks": failed, "warnings": warnings, "checks": checks, "details": details}
    write_result(SKILL, Path(__file__).name, "leakage_audit.json", payload)

    lines = ["# Mechanical leakage audit (script output)", "",
             "Produced by `.claude/skills/leakage-auditing-reporting/scripts/audit_leakage.py`. "
             "The holdout file was hashed only; its contents were not read.", "",
             f"**Verdict: {verdict}**", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in checks.items()]
    lines += ["", f"- Shuffled-target CV ROC-AUC: {details['shuffled_target_roc_auc_mean']}",
              f"- Max |difference| between independently recomputed and reported CV metrics: {worst:.2e}",
              f"- Rows seen by preprocessing fits per fold: {details['fold_fit_rows']}",
              f"- read_split calls found: {len(scan['read_split_calls'])}, non-train: {len(scan['non_train_reads'])}",
              "- Direct fit calls for manual review: "
              + (", ".join(f"`{c['file']}:{c['line']}`" for c in scan["direct_fit_calls_for_review"]) or "none"),
              "- Holdout references in tests (disclosure; split-integrity checks only): "
              + (", ".join(f"`{r['file']}:{r['line']}`" for r in scan["holdout_references_in_tests_for_disclosure"]) or "none")]
    lines += [f"- WARNING: {w}" for w in warnings]
    (PHASE3_DIR / "leakage_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"verdict: {verdict}; failed: {failed}")


if __name__ == "__main__":
    main()
