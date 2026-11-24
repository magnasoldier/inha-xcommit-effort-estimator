import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _options(form: dict, field_id: str) -> list[str]:
    field = next(item for item in form["body"] if item["id"] == field_id)
    return field["attributes"]["options"]


def test_gitignore_first_line():
    assert (ROOT / ".gitignore").read_text().splitlines()[0] == "internal-docs/"


def test_no_internal_files_tracked():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    forbidden = ("internal-docs/", "CLAUDE.md", ".claude/")
    assert [path for path in tracked if path.startswith(forbidden)] == []


def test_work_log_form():
    form = yaml.safe_load((ROOT / ".github/ISSUE_TEMPLATE/work-log.yml").read_text())
    ids = {item["id"] for item in form["body"]}
    assert form["labels"] == ["work-log"]
    assert {"description", "type", "priority", "member", "hours_spent", "task_id"} <= ids
    assert _options(form, "type") == ["Bug", "Feature", "Improvement", "Task"]
    assert _options(form, "priority") == ["Critical", "High", "Medium", "Low"]
    assert len(_options(form, "member")) == 6


def test_ci_workflow_jobs():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert {"python", "frontend", "hygiene"} <= set(workflow["jobs"])
    steps = workflow["jobs"]["python"]["steps"]
    setup = next(step for step in steps if "setup-python" in step.get("uses", ""))
    assert setup["with"]["python-version"] == "3.11"
