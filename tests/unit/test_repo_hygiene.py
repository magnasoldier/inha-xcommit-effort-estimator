import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_gitignore_first_line():
    assert (ROOT / ".gitignore").read_text().splitlines()[0] == "internal-docs/"


def test_no_internal_files_tracked():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    forbidden = ("internal-docs/", "CLAUDE.md", ".claude/")
    assert [path for path in tracked if path.startswith(forbidden)] == []


def test_ci_workflow_jobs():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert {"python", "frontend", "hygiene"} <= set(workflow["jobs"])
    steps = workflow["jobs"]["python"]["steps"]
    setup = next(step for step in steps if "setup-python" in step.get("uses", ""))
    assert setup["with"]["python-version"] == "3.11"
