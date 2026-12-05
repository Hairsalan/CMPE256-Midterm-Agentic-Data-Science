"""Run Phase 1 data preparation: python scripts/prepare_data.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adult_income.prepare_data import main  # noqa: E402

if __name__ == "__main__":
    main()
