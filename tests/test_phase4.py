"""Phase 4 tests: grouped CV, duplicate isolation, threshold rule, metrics, holdout access, audits.

Holdout-access tests use a fake "holdout" built from TRAINING rows in a temporary folder, so the real
holdout file is never read by the test suite. Tests on the real Phase 4 artifacts skip until they exist.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from adult_income import RANDOM_SEED
from adult_income import final
from adult_income.data import ATTRIBUTE_COLUMNS, CHECKSUM_FILE, SPLIT_DIR, read_split, sha256, write_split
from adult_income.evaluation import (
    add_age_band, bootstrap_ci, classification_metrics, select_f1_threshold, subgroup_table,
)
from adult_income.features import MODEL_FEATURES, split_features_target
from adult_income.holdout import HoldoutPaths, critic_verdict, evaluate_once, read_log, report_from_saved_predictions
from adult_income.models import FINAL_METRICS, cross_validate_model, make_grouped_cv
from adult_income.split import duplicate_group_ids
from adult_income.train import json_safe
from adult_income.models import candidate_models

ROOT = Path(__file__).resolve().parents[1]
PHASE4 = ROOT / "reports" / "phase4"
needs_data = pytest.mark.skipif(not (SPLIT_DIR / "train.csv").exists(), reason="run scripts/prepare_data.py first")


def synthetic(n=400, seed=0):
    """Adult-like rows with many exact duplicates, some with conflicting labels."""
    rng = np.random.default_rng(seed)
    base = read_split("train").sample(n // 4, random_state=seed) if (SPLIT_DIR / "train.csv").exists() else None
    df = pd.concat([base] * 4, ignore_index=True)  # every record appears 4 times
    df["income"] = np.where(rng.random(len(df)) < 0.3, ">50K", "<=50K")  # conflicting labels within groups
    df["row_id"] = np.arange(len(df))
    return df


# ---------------------------------------------------------------- grouped cross-validation

def test_grouped_splitter_is_stratified_group_kfold_5_seed_42():
    cv = make_grouped_cv()
    assert isinstance(cv, StratifiedGroupKFold)
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, RANDOM_SEED)


@needs_data
def test_grouped_cv_without_groups_is_refused_not_silently_ungrouped():
    df = synthetic()
    X, y = split_features_target(df)
    with pytest.raises(ValueError, match="requires groups"):
        cross_validate_model(candidate_models()["DummyClassifier"], X, y, cv=make_grouped_cv())


@needs_data
def test_identical_records_with_conflicting_labels_share_a_group():
    df = synthetic()
    groups = duplicate_group_ids(df)
    assert groups.nunique() == len(df) // 4
    conflicting = df.groupby(groups)["income"].nunique()
    assert (conflicting > 1).any()  # conflicting labels exist and are still one group each
    assert "income" not in ATTRIBUTE_COLUMNS and "row_id" not in ATTRIBUTE_COLUMNS and "source" not in ATTRIBUTE_COLUMNS


@needs_data
def test_duplicates_never_cross_folds():
    df = synthetic()
    X, y = split_features_target(df)
    groups = duplicate_group_ids(df)
    folds = final.grouped_folds(X, y, groups)
    dist = final.fold_distribution(y, groups, folds)
    assert dist["groups_crossing_train_validation"].sum() == 0
    assert final.groups_in_one_validation_fold(groups, folds)
    assert dist["validation_rows"].sum() == len(df)


@needs_data
def test_group_ids_are_not_model_features():
    X, _ = split_features_target(synthetic())
    assert list(X.columns) == MODEL_FEATURES


@needs_data
def test_real_training_folds_isolate_duplicates_and_report_class_distribution():
    df, X, y, groups = final.training_data()
    folds = final.grouped_folds(X, y, groups)
    dist = final.fold_distribution(y, groups, folds)
    assert dist["groups_crossing_train_validation"].tolist() == [0] * 5
    assert (dist["validation_positive_rate"] - y.mean()).abs().max() < 0.01
    if final.DISTRIBUTION_CSV.exists():
        saved = pd.read_csv(final.DISTRIBUTION_CSV)
        assert saved["validation_positives"].tolist() == dist["validation_positives"].tolist()


# ---------------------------------------------------------------- threshold selection

def test_threshold_rule_maximizes_f1():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    s = np.array([0.05, 0.15, 0.32, 0.36, 0.45, 0.70, 0.62, 0.90])
    result = select_f1_threshold(y, s)
    table = result["table"]
    assert result["f1"] == pytest.approx(table["f1"].max())
    assert f1_score(y, (s >= result["threshold"]).astype(int)) == pytest.approx(result["f1"])


def test_threshold_ties_go_to_the_value_closest_to_0_5():
    y, s = np.array([0, 1]), np.array([0.2, 0.8])  # every threshold in (0.2, 0.8] gives F1 = 1
    result = select_f1_threshold(y, s)
    assert result["threshold"] == 0.5 and result["n_tied"] > 1


@needs_data
def test_saved_threshold_reproduces_from_training_oof_predictions():
    if not final.FINAL_CONFIG.exists():
        pytest.skip("Phase 4 selection not run yet")
    config = json.loads(final.FINAL_CONFIG.read_text(encoding="utf-8"))
    oof = pd.read_csv(final.OOF_CSV)
    assert oof["row_id"].tolist() == read_split("train")["row_id"].tolist()  # training rows only
    assert select_f1_threshold(oof["y_true"], oof["y_score"])["threshold"] == config["decision_threshold"]
    assert config["evidence_sha256"]["reports/phase4_oof_predictions.csv"] == sha256(final.OOF_CSV)


# ---------------------------------------------------------------- metrics

def test_confusion_matrix_and_balanced_accuracy_hand_checked():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.8, 0.6, 0.3, 0.2])
    m = classification_metrics(y, s, 0.5)  # predictions [0,0,1,1,0,0]
    assert m["confusion_matrix"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 2}
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    m = classification_metrics(y, s, 0.35)  # predictions [0,1,1,1,0,0]
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert set(m) == set(FINAL_METRICS) | {"confusion_matrix"}


def test_metrics_match_sklearn_on_random_scores():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    m, p = classification_metrics(y, s, 0.4), (s >= 0.4).astype(int)
    expected = {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
                "precision": precision_score(y, p), "recall": recall_score(y, p), "f1": f1_score(y, p),
                "roc_auc": roc_auc_score(y, s), "average_precision": average_precision_score(y, s)}
    for k, v in expected.items():
        assert m[k] == pytest.approx(v, abs=1e-12)


def test_age_bands_and_subgroups_use_one_threshold():
    pred = pd.DataFrame({"y_true": [0, 1, 0, 1, 1, 0], "y_score": [0.2, 0.9, 0.6, 0.3, 0.8, 0.1],
                         "sex": ["Male", "Male", "Female", "Female", "Male", "Female"],
                         "race": ["White"] * 5 + ["Other"], "age": [17, 24, 25, 64, 65, 90]})
    assert add_age_band(pred)["age_band"].tolist() == ["17-24", "17-24", "25-34", "55-64", "65+", "65+"]
    table = subgroup_table(pred, 0.5)
    assert set(table["attribute"]) == {"sex", "race", "age_band"}
    male = table[(table["attribute"] == "sex") & (table["group"] == "Male")].iloc[0]
    assert (male["tp"], male["fp"], male["tn"], male["fn"]) == (2, 0, 1, 0)
    other = table[(table["attribute"] == "race") & (table["group"] == "Other")].iloc[0]
    assert np.isnan(other["roc_auc"]) and other["small_group"]  # one class only, tiny group


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    a, b = bootstrap_ci(y, s, 0.5, n_boot=50), bootstrap_ci(y, s, 0.5, n_boot=50)
    assert a == b
    point = classification_metrics(y, s, 0.5)
    for k in FINAL_METRICS:
        assert a[k]["low"] <= point[k] <= a[k]["high"]


# ---------------------------------------------------------------- holdout access restrictions

def test_read_split_refuses_the_holdout():
    with pytest.raises(PermissionError):
        read_split("holdout")


def test_only_split_creation_and_the_controlled_evaluator_name_the_holdout_file():
    named = set()
    for path in (ROOT / "src" / "adult_income").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "holdout.csv" in node.value:
                named.add(path.name)
    assert named <= {"prepare_data.py", "holdout.py"}


def test_critic_verdict_parsing(tmp_path):
    f = tmp_path / "review.md"
    f.write_text("text\nVERDICT: FIX-FIRST\nmore\n**VERDICT: GO**\n", encoding="utf-8")
    assert critic_verdict(f) == "GO"
    f.write_text("verdict go, but no verdict line\n", encoding="utf-8")
    assert critic_verdict(f) is None


def fake_setup(tmp_path, verdict="GO"):
    """Fake holdout (training rows) + approval + config in tmp_path; returns (paths, train subset, sha)."""
    train = read_split("train")
    fit_rows, fake_holdout = train.iloc[:3000], train.iloc[3000:3600]
    write_split(fake_holdout, tmp_path / "fake_holdout.csv")
    (tmp_path / "approval.md").write_text(f"review\nVERDICT: {verdict}\n", encoding="utf-8")
    pipe = candidate_models()["LogisticRegression"]
    config = {"selected_model": "LogisticRegression", "decision_threshold": 0.35,
              "params": json_safe(pipe.named_steps["model"].get_params())}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    paths = HoldoutPaths(holdout=tmp_path / "fake_holdout.csv", approval=tmp_path / "approval.md",
                         log=tmp_path / "log.json", config=tmp_path / "config.json",
                         predictions=tmp_path / "pred.csv", metrics=tmp_path / "metrics.json",
                         subgroups=tmp_path / "subgroups.csv", report=tmp_path / "report.md", oof=tmp_path / "none.csv")
    return paths, fit_rows, sha256(tmp_path / "fake_holdout.csv")


@needs_data
@pytest.mark.parametrize("verdict", ["FIX-FIRST", "STOP"])
def test_holdout_evaluation_requires_a_go_verdict(tmp_path, verdict):
    paths, fit_rows, sha = fake_setup(tmp_path, verdict)
    with pytest.raises(PermissionError, match="not GO"):
        evaluate_once(paths, train_df=fit_rows, recorded_sha256=sha, n_boot=10)
    assert not paths.log.exists() and not paths.predictions.exists()  # nothing was read


@needs_data
def test_holdout_is_read_once_and_metrics_recompute_from_saved_predictions(tmp_path):
    paths, fit_rows, sha = fake_setup(tmp_path)
    results = evaluate_once(paths, train_df=fit_rows, recorded_sha256=sha, n_boot=20)
    log = read_log(paths.log)
    assert len(log) == 1 and log[0]["checksum_match"] and log[0]["observed_sha256"] == sha
    assert log[0]["status"] == "predictions saved"
    with pytest.raises(PermissionError, match="already accessed"):
        evaluate_once(paths, train_df=fit_rows, recorded_sha256=sha, n_boot=20)

    pred = pd.read_csv(paths.predictions)
    assert len(pred) == 600 and (pred["y_pred"] == (pred["y_score"] >= 0.35).astype(int)).all()
    recomputed = classification_metrics(pred["y_true"], pred["y_score"], 0.35)
    saved = json.loads(paths.metrics.read_text(encoding="utf-8"))
    for k in FINAL_METRICS:
        assert saved["metrics"][k] == pytest.approx(recomputed[k], abs=1e-12) == results["metrics"][k]
    assert saved["confusion_matrix"] == recomputed["confusion_matrix"]
    assert set(pd.read_csv(paths.subgroups)["attribute"]) == {"sex", "race", "age_band"}
    assert report_from_saved_predictions(paths, n_boot=20)["metrics"] == saved["metrics"]  # no holdout reread

    pred.loc[0, "y_score"] = 0.123  # tampering with the saved predictions is detected
    pred.to_csv(paths.predictions, index=False)
    with pytest.raises(RuntimeError, match="differ"):
        report_from_saved_predictions(paths, n_boot=20)


@needs_data
def test_checksum_mismatch_aborts_and_still_counts_as_the_access(tmp_path):
    paths, fit_rows, _ = fake_setup(tmp_path)
    with pytest.raises(RuntimeError, match="checksum"):
        evaluate_once(paths, train_df=fit_rows, recorded_sha256="0" * 64, n_boot=10)
    assert read_log(paths.log)[0]["status"].startswith("aborted")
    with pytest.raises(PermissionError):
        evaluate_once(paths, train_df=fit_rows, recorded_sha256="0" * 64, n_boot=10)


# ---------------------------------------------------------------- real Phase 4 artifacts

def real(path):
    if not path.exists():
        pytest.skip(f"{path.name} not produced yet")
    return path


def test_grouped_model_comparison_has_all_metrics_and_follows_the_rule():
    summary = pd.read_csv(real(final.COMPARISON_CSV)).set_index("model")
    assert set(summary.index) == {"DummyClassifier", "LogisticRegression", "RandomForestClassifier"}
    assert all(f"{m}_{s}" in summary for m in FINAL_METRICS for s in ("mean", "std"))
    config = json.loads(real(final.FINAL_CONFIG).read_text(encoding="utf-8"))
    assert config["selected_model"] == summary.drop(index="DummyClassifier")["roc_auc_mean"].idxmax()
    assert config["cross_validation"]["splitter"] == "StratifiedGroupKFold"


def test_real_holdout_was_accessed_exactly_once_with_matching_checksum():
    log = read_log(real(PHASE4 / "holdout_access_log.json"))
    recorded = json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))["splits"]["holdout.csv"]
    assert len(log) == 1 and log[0]["status"] == "predictions saved"
    assert log[0]["recorded_sha256"] == log[0]["observed_sha256"] == recorded == sha256(SPLIT_DIR / "holdout.csv")
    assert log[0]["authorized_by"]["verdict"] == "GO"


def test_real_holdout_metrics_recompute_from_saved_predictions():
    saved = json.loads(real(ROOT / "reports" / "phase4_holdout_metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(real(ROOT / "reports" / "phase4_holdout_predictions.csv"))
    assert sha256(ROOT / "reports" / "phase4_holdout_predictions.csv") == saved["predictions_sha256"]
    recomputed = classification_metrics(pred["y_true"], pred["y_score"], saved["decision_threshold"])
    for k in FINAL_METRICS:
        assert saved["metrics"][k] == pytest.approx(recomputed[k], abs=1e-12)
    assert saved["confusion_matrix"] == recomputed["confusion_matrix"]


def test_critic_verdicts_and_mechanical_audits_are_go():
    assert critic_verdict(real(PHASE4 / "04_critic_pre_holdout.md")) == "GO"
    pre = json.loads(real(PHASE4 / "leakage_audit_pre_holdout.json").read_text(encoding="utf-8"))
    assert pre["verdict"] == "go" and all(pre["checks"].values())
    assert critic_verdict(real(PHASE4 / "06_critic_post_holdout.md")) == "GO"
    post = json.loads(real(PHASE4 / "leakage_audit_post_holdout.json").read_text(encoding="utf-8"))
    assert post["verdict"] == "go" and all(post["checks"].values())
    for key in ("exactly_one_logged_holdout_access", "holdout_checksum_recorded_equals_observed_equals_current",
                "reported_holdout_metrics_recompute_from_saved_predictions", "model_and_threshold_unchanged_since_access"):
        assert post["checks"][key]
