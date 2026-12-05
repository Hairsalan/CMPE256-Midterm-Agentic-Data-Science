"""Phase 1 tests: dataset loading, missing-value handling and split integrity.

Unit tests use small synthetic files that mimic the official formats and always run.
Integration tests use the real downloaded data and are skipped if it is not present
(run `python scripts/prepare_data.py` first).
"""

import json

import numpy as np
import pandas as pd
import pytest

from adult_income import RANDOM_SEED
from adult_income.data import (
    ATTRIBUTE_COLUMNS, CHECKSUM_FILE, COLUMNS, MISSING_MARKER, NEGATIVE_LABEL, NUMERIC_COLUMNS,
    POSITIVE_LABEL, RAW_DIR, SPLIT_DIR, TARGET, load_combined, load_raw_file, read_split, sha256,
    write_split,
)
from adult_income.split import duplicate_group_ids, stratified_group_split

TRAIN_FORMAT = (
    "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n"
    "50, ?, 83311, Bachelors, 13, Married-civ-spouse, ?, Husband, White, Male, 0, 0, 13, ?, >50K\n"
    "\n"
)
TEST_FORMAT = (
    "|1x3 Cross validator\n"
    "25, Private, 226802, 11th, 7, Never-married, Machine-op-inspct, Own-child, Black, Male, 0, 0, 40, United-States, <=50K.\n"
    "44, Private, 160323, Some-college, 10, Married-civ-spouse, Machine-op-inspct, Husband, Black, Male, 7688, 0, 40, United-States, >50K.\n"
    "\n"
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def synthetic_dataset(n=500, n_duplicated=40, seed=0):
    """A random dataset in the combined format, with some exact and label-conflicting duplicates."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 5, n) for c in NUMERIC_COLUMNS})
    for c in ATTRIBUTE_COLUMNS:
        if c not in NUMERIC_COLUMNS:
            values = rng.choice(["a", "b", "c", None], n)
            df[c] = pd.Series(values, dtype="str")
    df["fnlwgt"] = rng.integers(10_000, 500_000, n)
    df[TARGET] = np.where(rng.random(n) < 0.25, POSITIVE_LABEL, NEGATIVE_LABEL)
    copies = df.sample(n_duplicated, random_state=seed)
    copies.loc[copies.index[:5], TARGET] = POSITIVE_LABEL  # some copies with conflicting labels
    df = pd.concat([df, copies], ignore_index=True)
    df.insert(0, "source", "train")
    df.insert(0, "row_id", np.arange(len(df)))
    return df


# ---------------------------------------------------------------- loading (unit)

def test_loads_training_file_format(tmp_path):
    df = load_raw_file(write(tmp_path, "adult.data", TRAIN_FORMAT))
    assert list(df.columns) == COLUMNS
    assert len(df) == 2  # trailing blank line ignored
    assert df.loc[0, "workclass"] == "State-gov"  # leading space stripped
    assert all(df[c].dtype == "int64" for c in NUMERIC_COLUMNS)
    assert list(df[TARGET]) == [NEGATIVE_LABEL, POSITIVE_LABEL]


def test_loads_test_file_format(tmp_path):
    df = load_raw_file(write(tmp_path, "adult.test", TEST_FORMAT))
    assert len(df) == 2  # "|1x3 Cross validator" header line skipped
    assert list(df[TARGET]) == [NEGATIVE_LABEL, POSITIVE_LABEL]  # trailing "." removed
    assert df.loc[0, "age"] == 25


def test_unexpected_label_is_rejected(tmp_path):
    bad = TRAIN_FORMAT.replace("<=50K", "maybe")
    with pytest.raises(ValueError, match="Unexpected target labels"):
        load_raw_file(write(tmp_path, "adult.data", bad))


# ---------------------------------------------------------------- missing values (unit)

def test_question_mark_becomes_missing(tmp_path):
    df = load_raw_file(write(tmp_path, "adult.data", TRAIN_FORMAT))
    assert df.loc[1, ["workclass", "occupation", "native-country"]].isna().all()
    assert df.loc[0].notna().all()
    assert not (df == MISSING_MARKER).any().any()


def test_only_question_mark_is_treated_as_missing(tmp_path):
    # Strings pandas would normally treat as missing (e.g. "NA", "None") must stay as values.
    text = TRAIN_FORMAT.replace("United-States", "NA", 1).replace("State-gov", "None", 1)
    df = load_raw_file(write(tmp_path, "adult.data", text))
    assert df.loc[0, "native-country"] == "NA"
    assert df.loc[0, "workclass"] == "None"


# ---------------------------------------------------------------- split (unit)

def test_duplicate_groups_treat_missing_values_as_equal():
    df = synthetic_dataset()
    a = df.iloc[[0]].copy()
    a["workclass"] = pd.Series([None], dtype="str", index=a.index)
    pair = pd.concat([a, a], ignore_index=True)
    groups = duplicate_group_ids(pair)
    assert groups.nunique() == 1


def test_split_keeps_duplicate_groups_together_and_is_stratified():
    df = synthetic_dataset()
    train, holdout = stratified_group_split(df, 0.2, RANDOM_SEED)
    groups = duplicate_group_ids(df).set_axis(df["row_id"])
    assert set(groups.loc[train["row_id"]]).isdisjoint(groups.loc[holdout["row_id"]])
    assert len(train) + len(holdout) == len(df)
    assert abs(len(holdout) / len(df) - 0.2) < 0.02
    rate = lambda d: (d[TARGET] == POSITIVE_LABEL).mean()  # noqa: E731
    assert abs(rate(train) - rate(holdout)) < 0.03


def test_split_is_reproducible():
    df = synthetic_dataset()
    first = stratified_group_split(df, 0.2, RANDOM_SEED)[1]["row_id"].tolist()
    second = stratified_group_split(df, 0.2, RANDOM_SEED)[1]["row_id"].tolist()
    other_seed = stratified_group_split(df, 0.2, RANDOM_SEED + 1)[1]["row_id"].tolist()
    assert first == second
    assert first != other_seed


# ---------------------------------------------------------------- real data (integration)

needs_data = pytest.mark.skipif(
    not (RAW_DIR / "adult.data").exists() or not (SPLIT_DIR / "train.csv").exists(),
    reason="real data not prepared; run `python scripts/prepare_data.py`",
)


@pytest.fixture(scope="module")
def combined():
    return load_combined()


@pytest.fixture(scope="module")
def checksums():
    return json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def splits(combined):
    # Rebuilt in memory from data/raw with the Phase 1 split code; the saved holdout file is never parsed
    # (it is read once, by adult_income.holdout). test_split_is_reproducible_from_raw_data proves both
    # rebuilt partitions are byte-identical to the saved files.
    return stratified_group_split(combined, 0.2, RANDOM_SEED)


@needs_data
def test_raw_files_are_unmodified(checksums):
    for name, expected in checksums["raw"].items():
        assert sha256(RAW_DIR / name) == expected, f"{name} differs from its recorded checksum"


@needs_data
def test_combined_dataset_shape_and_labels(combined):
    assert len(combined) == 32_561 + 16_281 == 48_842
    assert (combined["source"] == "train").sum() == 32_561
    assert (combined["source"] == "test").sum() == 16_281
    assert list(combined.columns) == ["row_id", "source"] + COLUMNS
    assert set(combined[TARGET]) == {POSITIVE_LABEL, NEGATIVE_LABEL}
    assert combined["row_id"].is_unique


@needs_data
def test_missing_values_only_where_expected(combined):
    assert not (combined == MISSING_MARKER).any().any()
    with_missing = {c for c in combined.columns if combined[c].isna().any()}
    assert with_missing == {"workclass", "occupation", "native-country"}
    assert combined[TARGET].notna().all()


@needs_data
def test_split_files_match_recorded_checksums(checksums):
    for name, expected in checksums["splits"].items():
        assert sha256(SPLIT_DIR / name) == expected


@needs_data
def test_split_sizes_and_coverage(combined, splits):
    train, holdout = splits
    assert len(train) + len(holdout) == len(combined)
    assert set(train["row_id"]).isdisjoint(holdout["row_id"])
    assert set(train["row_id"]) | set(holdout["row_id"]) == set(combined["row_id"])
    assert abs(len(holdout) / len(combined) - 0.20) < 0.005


@needs_data
def test_split_is_stratified(splits):
    train, holdout = splits
    rate = lambda d: (d[TARGET] == POSITIVE_LABEL).mean()  # noqa: E731
    assert abs(rate(train) - rate(holdout)) < 0.005


@needs_data
def test_no_identical_record_crosses_partitions(combined, splits):
    train, holdout = splits
    groups = duplicate_group_ids(combined).set_axis(combined["row_id"])
    assert set(groups.loc[train["row_id"]]).isdisjoint(groups.loc[holdout["row_id"]])


@needs_data
def test_saved_training_split_round_trips_exactly(splits):
    # The saved training file must hold exactly the cleaned rows, including missing values.
    train, _ = splits
    expected = train.sort_values("row_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(read_split("train"), expected, check_dtype=False)


@needs_data
def test_split_is_reproducible_from_raw_data(combined, checksums, tmp_path):
    train, holdout = stratified_group_split(combined, 0.2, RANDOM_SEED)
    write_split(train, tmp_path / "train.csv")
    write_split(holdout, tmp_path / "holdout.csv")
    assert sha256(tmp_path / "train.csv") == checksums["splits"]["train.csv"]
    assert sha256(tmp_path / "holdout.csv") == checksums["splits"]["holdout.csv"]
