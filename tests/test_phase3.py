"""Phase 3 tests: skills, agent definitions, holdout protection and the existing ML workflow."""

import ast
import json
import py_compile
import re
from pathlib import Path

import pandas as pd
import pytest

from adult_income.data import CHECKSUM_FILE, SPLIT_DIR, read_split, sha256
from adult_income.features import split_features_target
from adult_income.models import SCORING, candidate_models, cross_validate_model

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / ".claude" / "skills"
AGENTS_DIR = ROOT / ".claude" / "agents"

SKILLS = [
    "data-profiling-cleaning", "exploratory-data-analysis", "feature-engineering", "model-preprocessing",
    "model-training", "model-evaluation", "leakage-auditing-reporting",
]
AGENT_SKILLS = {
    "supervisor": [],
    "data-analyst": ["data-profiling-cleaning", "exploratory-data-analysis"],
    "feature-engineer": ["feature-engineering", "model-preprocessing"],
    "modeling-agent": ["model-training", "model-evaluation"],
    "critic": ["leakage-auditing-reporting"],
}
REQUIRED_SECTIONS = ["## Purpose", "## When to use", "## Required inputs", "## Steps", "## Expected outputs",
                     "## Validation checks", "## Data leakage precautions"]


def frontmatter(path: Path) -> dict:
    """Parse the simple YAML frontmatter used here: `key: value` lines and `key:` + `  - item` lists."""
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, f"{path} has no frontmatter block"
    data, current = {}, None
    for line in match.group(1).splitlines():
        if re.match(r"^\s+-\s+", line):
            assert current, f"list item without a key in {path}"
            data[current].append(line.split("-", 1)[1].strip())
        elif ":" in line:
            key, value = line.split(":", 1)
            current = key.strip()
            data[current] = value.strip() if value.strip() else []
    return data


def as_list(value) -> list:
    return value if isinstance(value, list) else [v.strip() for v in value.split(",") if v.strip()]


# ---------------------------------------------------------------- skills

@pytest.mark.parametrize("skill", SKILLS)
def test_skill_has_valid_frontmatter(skill):
    meta = frontmatter(SKILLS_DIR / skill / "SKILL.md")
    assert meta["name"] == skill
    assert re.fullmatch(r"[a-z0-9-]{1,64}", meta["name"])
    assert isinstance(meta["description"], str) and 20 <= len(meta["description"]) <= 1024


@pytest.mark.parametrize("skill", SKILLS)
def test_skill_has_required_sections_and_reasonable_length(skill):
    text = (SKILLS_DIR / skill / "SKILL.md").read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert section in text, f"{skill} is missing '{section}'"
    assert len(text.splitlines()) < 500


@pytest.mark.parametrize("skill", SKILLS)
def test_skill_scripts_exist_compile_and_are_stamped(skill):
    text = (SKILLS_DIR / skill / "SKILL.md").read_text(encoding="utf-8")
    referenced = set(re.findall(rf"\.claude/skills/{skill}/scripts/([\w.]+\.py)", text))
    assert referenced, f"{skill} SKILL.md references no script"
    for name in referenced:
        script = SKILLS_DIR / skill / "scripts" / name
        assert script.is_file(), f"missing {script}"
        py_compile.compile(str(script), doraise=True)
        assert f'SKILL = "{skill}"' in script.read_text(encoding="utf-8"), "script must stamp its skill name"


@pytest.mark.parametrize("script", sorted(SKILLS_DIR.glob("*/scripts/*.py")), ids=lambda p: p.parent.parent.name)
def test_skill_scripts_only_read_the_training_split(script):
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "read_split":
            if script.name == "audit_leakage.py" and node.args[0].value == "holdout":
                continue  # the auditor's guard test: read_split("holdout") must raise PermissionError
            assert isinstance(node.args[0], ast.Constant) and node.args[0].value == "train"


# ---------------------------------------------------------------- agents

def test_all_five_agent_definitions_exist():
    assert {p.stem for p in AGENTS_DIR.glob("*.md")} == set(AGENT_SKILLS)


@pytest.mark.parametrize("agent", AGENT_SKILLS)
def test_agent_frontmatter_and_skills(agent):
    meta = frontmatter(AGENTS_DIR / f"{agent}.md")
    assert meta["name"] == agent
    assert isinstance(meta["description"], str) and meta["description"]
    assert as_list(meta.get("skills", [])) == AGENT_SKILLS[agent]
    for skill in AGENT_SKILLS[agent]:
        assert (SKILLS_DIR / skill / "SKILL.md").is_file(), f"{agent} references missing skill {skill}"


def test_every_skill_is_assigned_to_exactly_one_agent():
    assigned = [s for skills in AGENT_SKILLS.values() for s in skills]
    assert sorted(assigned) == sorted(SKILLS)


def test_critic_is_read_only():
    meta = frontmatter(AGENTS_DIR / "critic.md")
    tools = as_list(meta["tools"])
    assert "Write" not in tools and "Edit" not in tools
    assert {"Write", "Edit"} <= set(as_list(meta["disallowedTools"]))
    assert {"Read", "Grep", "Bash"} <= set(tools)


def test_specialists_cannot_delegate_and_supervisor_can():
    for agent in ("data-analyst", "feature-engineer", "modeling-agent", "critic"):
        assert "Agent" not in as_list(frontmatter(AGENTS_DIR / f"{agent}.md")["tools"])
    assert "Agent" in as_list(frontmatter(AGENTS_DIR / "supervisor.md")["tools"])


def test_project_settings_deny_holdout_access():
    deny = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    assert "Read(**/holdout.csv)" in deny
    assert "Write(./data/splits/**)" in deny and "Edit(./data/raw/**)" in deny


# ---------------------------------------------------------------- data and ML workflow (real data)

needs_data = pytest.mark.skipif(not (SPLIT_DIR / "train.csv").exists(), reason="run scripts/prepare_data.py first")


@needs_data
def test_holdout_is_untouched():
    recorded = json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))["splits"]
    assert sha256(SPLIT_DIR / "holdout.csv") == recorded["holdout.csv"]
    assert sha256(SPLIT_DIR / "train.csv") == recorded["train.csv"]


@needs_data
def test_existing_ml_workflow_reproduces_reported_results():
    """Re-run the LogisticRegression CV on the real training split; it must match the committed report."""
    X, y = split_features_target(read_split("train"))
    folds = cross_validate_model(candidate_models()["LogisticRegression"], X, y, n_jobs=-1)
    reported = pd.read_csv(ROOT / "reports" / "phase2_model_comparison.csv").set_index("model")
    for metric in SCORING:
        assert folds[f"test_{metric}"].mean() == pytest.approx(reported.loc["LogisticRegression", f"{metric}_mean"], abs=1e-6)
