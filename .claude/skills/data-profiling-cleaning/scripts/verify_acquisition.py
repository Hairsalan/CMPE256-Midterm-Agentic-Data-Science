"""Skill data-profiling-cleaning: re-run dataset acquisition and preparation without changing any data.

1. Acquisition: downloads the official UCI archive again into a temporary folder and compares the
   SHA-256 of the archive and its members with data/checksums.json (a failed download is reported,
   not hidden).
2. Preparation: re-parses data/raw with the Phase 1 stateless cleaning, re-runs the duplicate-safe
   stratified group split in memory, and checks the regenerated TRAINING partition is byte-identical
   to data/splits/train.csv. For the holdout partition only row ids and duplicate groups are used
   (disjointness, no group crossing); the saved holdout file is not opened.
Nothing in data/ is written.

Usage (from the project root):  .venv/Scripts/python.exe .claude/skills/data-profiling-cleaning/scripts/verify_acquisition.py
Output: reports/phase4/data_acquisition.json
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from adult_income import RANDOM_SEED  # noqa: E402
from adult_income.data import (  # noqa: E402
    RAW_MEMBERS, RAW_ZIP_NAME, UCI_URL, download_raw, load_combined, sha256, write_split,
)
from adult_income.prepare_data import HOLDOUT_FRACTION, split_integrity  # noqa: E402
from adult_income.skill_tools import recorded_checksums, write_result  # noqa: E402
from adult_income.split import stratified_group_split  # noqa: E402

SKILL = "data-profiling-cleaning"


def main() -> None:
    recorded = recorded_checksums()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            download_raw(raw_dir=tmp / "raw")
            fresh = {name: sha256(tmp / "raw" / name) == recorded["raw"][name] for name in (RAW_ZIP_NAME, *RAW_MEMBERS)}
            download = {"ok": True, "url": UCI_URL, "matches_recorded_checksums": fresh}
        except Exception as exc:  # network problems are reported explicitly
            download = {"ok": False, "url": UCI_URL, "error": f"{type(exc).__name__}: {exc}"}

        df = load_combined()  # Phase 1 stateless cleaning of data/raw
        train, holdout_part = stratified_group_split(df, HOLDOUT_FRACTION, RANDOM_SEED)
        write_split(train, tmp / "train.csv")
        train_identical = sha256(tmp / "train.csv") == recorded["splits"]["train.csv"]
        integrity = split_integrity(df, train, holdout_part[["row_id"]])

    checks = {
        "fresh_download_matches_recorded_checksums": bool(download["ok"] and all(download["matches_recorded_checksums"].values())),
        "combined_rows_match_record": len(df) == recorded["row_counts"]["combined"],
        "regenerated_train_partition_identical_to_saved": train_identical,
        "train_rows_match_record": len(train) == recorded["row_counts"]["train"],
        "row_ids_disjoint_and_complete": bool(integrity["row_ids_disjoint"] and integrity["row_ids_cover_all_rows"]),
        "no_duplicate_group_crosses_train_holdout": integrity["duplicate_groups_crossing_partitions"] == 0,
    }
    write_result(SKILL, Path(__file__).name, "data_acquisition.json", {
        "download": download, "split_parameters": recorded["split_parameters"],
        "rows": {"combined": len(df), "train": len(train), "holdout_partition": len(holdout_part)},
        "integrity": integrity, "checks": checks, "all_checks_passed": all(checks.values()),
        "data_written": False,
    })
    print(f"acquisition and preparation checks passed: {all(checks.values())}")


if __name__ == "__main__":
    main()
