"""Skill data-profiling-cleaning: profile the training split and verify the Phase 1 stateless cleaning.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/profile_training_split.py
Output: reports/phase3/data_profile.json
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income.data import (  # noqa: E402
    CATEGORICAL_COLUMNS, COLUMNS, MISSING_MARKER, NEGATIVE_LABEL, NUMERIC_COLUMNS, POSITIVE_LABEL,
    TARGET, read_split,
)
from adult_income.skill_tools import checksum_status, require_unchanged_training_split, write_result  # noqa: E402
from adult_income.split import duplicate_summary  # noqa: E402

SKILL = "data-profiling-cleaning"


def main() -> None:
    require_unchanged_training_split()
    df = read_split("train")  # training split only

    string_cols = CATEGORICAL_COLUMNS + [TARGET, "source"]
    checks = {
        "expected_columns": list(df.columns) == ["row_id", "source"] + COLUMNS,
        "row_id_unique": bool(df["row_id"].is_unique),
        "labels_are_binary": set(df[TARGET].unique()) == {POSITIVE_LABEL, NEGATIVE_LABEL},
        "no_question_mark_sentinels": not bool((df[string_cols] == MISSING_MARKER).any().any()),
        "no_untrimmed_strings": not any(
            bool((df[c].dropna() != df[c].dropna().str.strip()).any()) for c in string_cols
        ),
        "no_trailing_period_labels": not bool(df[TARGET].str.endswith(".").any()),
        "numeric_columns_are_int64": all(str(df[c].dtype) == "int64" for c in NUMERIC_COLUMNS),
        "target_has_no_missing": not bool(df[TARGET].isna().any()),
    }
    missing = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}

    payload = {
        "input": "data/splits/train.csv",
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "target_counts": {k: int(v) for k, v in df[TARGET].value_counts().items()},
        "positive_rate": round(float((df[TARGET] == POSITIVE_LABEL).mean()), 6),
        "missing_by_column": missing,
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        "duplicates_within_train": duplicate_summary(df),
        "source_counts": {k: int(v) for k, v in df["source"].value_counts().items()},
        "cleaning_checks": checks,
        "checksums_match": checksum_status(),
        "all_checks_passed": all(checks.values()),
    }
    write_result(SKILL, Path(__file__).name, "data_profile.json", payload)
    print(f"rows={len(df):,} missing={missing} checks_passed={payload['all_checks_passed']}")


if __name__ == "__main__":
    main()
