import argparse
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from data_pipeline.collect import read_raw

ISSUE_ID_PATTERN = re.compile(r"^(mariadb|atlassian|apache):[A-Z][A-Z0-9_]*-\d+$")
AUTHOR_HASH_PATTERN = re.compile(r"^[0-9a-f]{12}$")
LABELED_KEYS = frozenset(
    {
        "source",
        "issue_id",
        "key",
        "project",
        "title",
        "description",
        "issue_type",
        "priority",
        "status",
        "resolution",
        "created",
        "resolved",
        "labels",
        "components",
        "n_issuelinks",
        "n_subtasks",
        "worklogs",
        "worklog_total",
    }
)
UNLABELED_KEYS = frozenset({"source", "issue_id", "title", "description", "issue_type"})
WORKLOG_KEYS = frozenset({"author_hash", "author_bot_name", "seconds", "started", "comment"})
MODES = ("labeled", "unlabeled")

Mode = Literal["labeled", "unlabeled"]


@dataclass
class ValidationReport:
    path: Path
    mode: str
    records: int = 0
    invalid: int = 0
    problems: Counter[str] = field(default_factory=Counter)


def common_problems(record: dict, expected_keys: frozenset[str]) -> list[str]:
    problems: list[str] = []
    if set(record) != expected_keys:
        problems.append("keys_mismatch")
    issue_id = record.get("issue_id")
    if not isinstance(issue_id, str) or not ISSUE_ID_PATTERN.match(issue_id):
        problems.append("bad_issue_id")
    elif issue_id.split(":", 1)[0] != record.get("source"):
        problems.append("source_mismatch")
    title = record.get("title")
    if not isinstance(title, str) or title.strip() == "":
        problems.append("empty_title")
    issue_type = record.get("issue_type")
    if not isinstance(issue_type, str) or issue_type == "":
        problems.append("bad_issue_type")
    return problems


def is_valid_seconds(worklog: dict) -> bool:
    seconds = worklog.get("seconds")
    return isinstance(seconds, int) and not isinstance(seconds, bool) and seconds >= 0


def is_valid_author_hash(worklog: dict) -> bool:
    author_hash = worklog.get("author_hash")
    if author_hash is None:
        return True
    return isinstance(author_hash, str) and AUTHOR_HASH_PATTERN.match(author_hash) is not None


def worklog_problems(record: dict) -> list[str]:
    raw = record.get("worklogs")
    worklogs = raw if isinstance(raw, list) else []
    entries = [item for item in worklogs if isinstance(item, dict)]
    problems: list[str] = []
    if len(entries) != len(worklogs) or any(set(item) != WORKLOG_KEYS for item in entries):
        problems.append("worklog_keys_mismatch")
    if not all(is_valid_seconds(item) for item in entries):
        problems.append("bad_seconds")
    if not all(is_valid_author_hash(item) for item in entries):
        problems.append("bad_author_hash")
    if record.get("worklog_total") != len(worklogs):
        problems.append("worklog_total_mismatch")
    if not worklogs:
        problems.append("no_worklogs")
    return problems


def validate_record(record: dict, mode: Mode) -> list[str]:
    if mode == "labeled":
        return common_problems(record, LABELED_KEYS) + worklog_problems(record)
    return common_problems(record, UNLABELED_KEYS)


def validate_file(path: Path, mode: Mode) -> ValidationReport:
    report = ValidationReport(path=path, mode=mode)
    for record in read_raw(path):
        report.records += 1
        problems = validate_record(record, mode)
        if problems:
            report.invalid += 1
            report.problems.update(problems)
    return report


def to_markdown(reports: list[ValidationReport]) -> str:
    lines = ["| source | mode | records | invalid | problems |", "| --- | --- | --- | --- | --- |"]
    for report in reports:
        problems = ", ".join(f"{code}: {count}" for code, count in sorted(report.problems.items())) or "—"
        cells = [report.path.parent.name, report.mode, str(report.records), str(report.invalid), problems]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def collect_reports(data_dir: Path) -> list[ValidationReport]:
    reports: list[ValidationReport] = []
    raw_dir = data_dir / "raw"
    if not raw_dir.exists():
        return reports
    for source_dir in sorted(path for path in raw_dir.iterdir() if path.is_dir()):
        for mode in MODES:
            path = source_dir / f"{mode}.jsonl.gz"
            if path.exists():
                reports.append(validate_file(path, mode))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.validate_raw")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    reports = collect_reports(args.data_dir)
    print(to_markdown(reports))
    return 1 if any(report.invalid > 0 for report in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
