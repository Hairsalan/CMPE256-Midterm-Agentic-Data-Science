"""LLM-free reproduction of the Phase 4 training-side workflow (grouped CV, model selection,
OOF threshold, frozen config). Training split only; the holdout is evaluated separately, once,
by .claude/skills/model-evaluation/scripts/evaluate_holdout.py after the critic's GO."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adult_income import final  # noqa: E402

if __name__ == "__main__":
    final.main()
