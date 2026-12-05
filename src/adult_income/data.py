"""Download, parse and combine the official UCI Adult files.

Only stateless cleaning happens here (nothing is learned from the data):
whitespace stripping, "?" -> missing, label normalization and dtype casting.
"""

from __future__ import annotations

import hashlib
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
CHECKSUM_FILE = PROJECT_ROOT / "data" / "checksums.json"
REPORT_FILE = PROJECT_ROOT / "reports" / "phase1_data_inspection.md"

RAW_ZIP_NAME = "adult.zip"
RAW_MEMBERS = ("adult.data", "adult.test", "adult.names")

# Column order as documented in adult.names.
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
TARGET = "income"
ATTRIBUTE_COLUMNS = [c for c in COLUMNS if c != TARGET]
NUMERIC_COLUMNS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_COLUMNS = [c for c in ATTRIBUTE_COLUMNS if c not in NUMERIC_COLUMNS]
PROVENANCE_COLUMNS = ["row_id", "source"]

POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"
MISSING_MARKER = "?"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_raw(raw_dir: Path = RAW_DIR, url: str = UCI_URL) -> None:
    """Download the official UCI zip and extract the original files.

    Existing files are never overwritten, so the original raw data is preserved.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / RAW_ZIP_NAME
    if not zip_path.exists():
        # Verify TLS against the certifi CA bundle: on some Windows machines the system
        # store contains an expired certificate that breaks Python's chain building.
        context = ssl.create_default_context(cafile=certifi.where())
        request = urllib.request.Request(url, headers={"User-Agent": "adult-income-course-project"})
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            zip_path.write_bytes(response.read())
    with zipfile.ZipFile(zip_path) as archive:
        for member in RAW_MEMBERS:  # only known members: no arbitrary paths from the archive
            target = raw_dir / member
            if not target.exists():
                target.write_bytes(archive.read(member))


def load_raw_file(path: Path) -> pd.DataFrame:
    """Parse one official Adult file (adult.data or adult.test) into a clean DataFrame.

    Handles the format differences between the two files:
    - adult.test starts with a non-data line ("|1x3 Cross validator"), which is skipped;
    - adult.test labels end with a period (">50K."), which is removed;
    - fields are separated by ", " and both files end with blank lines.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        first_line = handle.readline()
    skiprows = 1 if first_line.startswith("|") else 0

    df = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        skiprows=skiprows,
        skipinitialspace=True,
        skip_blank_lines=True,
        dtype=str,
        na_values=[MISSING_MARKER],
        keep_default_na=False,  # only "?" means missing; never reinterpret other strings
    )

    for col in CATEGORICAL_COLUMNS + [TARGET]:
        df[col] = df[col].str.strip()
    df[TARGET] = df[TARGET].str.rstrip(".")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    labels = set(df[TARGET].dropna().unique())
    if df[TARGET].isna().any() or not labels <= {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError(f"Unexpected target labels in {path.name}: {sorted(labels)}")
    return df


def load_combined(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Combine adult.data and adult.test, adding provenance columns row_id and source.

    row_id is the position in the combined file order; source is the official file
    ("train" or "test") a row came from. Neither is a model feature.
    """
    train = load_raw_file(raw_dir / "adult.data")
    test = load_raw_file(raw_dir / "adult.test")
    train.insert(0, "source", "train")
    test.insert(0, "source", "test")
    combined = pd.concat([train, test], ignore_index=True)
    combined.insert(0, "row_id", np.arange(len(combined), dtype="int64"))
    return combined


TRAIN_SPLIT = "train"


def parse_split_csv(source) -> pd.DataFrame:
    """Parse a saved split file (path or file-like) with the same dtypes as load_combined."""
    df = pd.read_csv(source, keep_default_na=False, na_values=[""])
    for col in NUMERIC_COLUMNS + ["row_id"]:
        df[col] = df[col].astype("int64")
    return df


def read_split(name: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Read the saved training split.

    Only the training split can be loaded here. The holdout file is opened exclusively by
    adult_income.holdout, once, after the critic's pre-holdout approval (CLAUDE.md rule 5).
    """
    if name != TRAIN_SPLIT:
        raise PermissionError(f"read_split only loads the training split, not {name!r}; "
                              "the holdout is read once by adult_income.holdout")
    return parse_split_csv(split_dir / f"{name}.csv")


def write_split(df: pd.DataFrame, path: Path) -> None:
    """Write a split deterministically (fixed row order and line endings) so its hash is stable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("row_id").to_csv(path, index=False, na_rep="", lineterminator="\n")
