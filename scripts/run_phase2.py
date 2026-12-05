"""Run Phase 2 (EDA + cross-validated model comparison): python scripts/run_phase2.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adult_income import eda, train  # noqa: E402

if __name__ == "__main__":
    eda.main()
    train.main()
