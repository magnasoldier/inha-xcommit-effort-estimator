from __future__ import annotations

import csv
import json
from pathlib import Path

AUDIT_COLUMNS = [
    "issue_id",
    "source",
    "tier",
    "human_hours",
    "n_worklogs",
    "n_loggers",
    "verdict",
    "reason",
    "note",
    "auditor",
    "audited_at",
]
VERDICTS = ("ok", "suspicious", "wrong")
REASONS = ("bot", "aggregate-of-subtasks", "partial-log", "review-only", "other")


def save_sample(entries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_sample(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_audit(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_audit(row: dict, path: Path) -> None:
    if set(row) != set(AUDIT_COLUMNS):
        raise ValueError(f"audit row keys must equal {AUDIT_COLUMNS}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
