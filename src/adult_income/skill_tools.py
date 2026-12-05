"""Small helpers shared by the project skill scripts in .claude/skills/*/scripts/.

Every skill script writes one JSON result to reports/phase4/ (Phase 3 results are kept in
reports/phase3/) stamped with the skill and
script that produced it, so skill usage can be verified from real outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

from adult_income.data import CHECKSUM_FILE, PROJECT_ROOT, RAW_DIR, SPLIT_DIR, sha256

OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase4"


def recorded_checksums() -> dict:
    return json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))


def checksum_status() -> dict:
    """Compare raw files and both splits to data/checksums.json.

    The holdout file is only hashed (bytes are read for SHA-256); its contents are never parsed.
    """
    recorded = recorded_checksums()
    status = {}
    for name, expected in recorded["raw"].items():
        status[f"data/raw/{name}"] = sha256(RAW_DIR / name) == expected
    for name, expected in recorded["splits"].items():
        status[f"data/splits/{name}"] = sha256(SPLIT_DIR / name) == expected
    return status


def require_unchanged_training_split() -> None:
    expected = recorded_checksums()["splits"]["train.csv"]
    if sha256(SPLIT_DIR / "train.csv") != expected:
        raise SystemExit("ABORT: data/splits/train.csv does not match data/checksums.json")


def write_result(skill: str, script: str, filename: str, payload: dict) -> Path:
    """Write a deterministic JSON result (no timestamps) stamped with its skill and script."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    record = {"skill": skill, "script": script, **payload}
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    print(f"[{skill}] wrote {path.relative_to(PROJECT_ROOT).as_posix()}")
    return path
