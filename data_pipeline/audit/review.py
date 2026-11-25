from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from data_pipeline.audit.store import REASONS, append_audit, load_audit

DESCRIPTION_LIMIT = 1500
COMMENT_LIMIT = 80
VERDICT_PROMPT = "Verdict [o]k / [s]uspicious / [w]rong / s[k]ip / [q]uit: "
REASON_PROMPT = "Reason 1=bot 2=aggregate-of-subtasks 3=partial-log 4=review-only 5=other: "
NOTE_PROMPT = "Note (optional): "
VERDICT_KEYS = {"o": "ok", "s": "suspicious", "w": "wrong"}


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _worklog_line(worklog: dict) -> str:
    bot_name = worklog.get("author_bot_name")
    author = f"BOT:{bot_name}" if bot_name is not None else worklog.get("author_hash") or "unknown"
    hours = worklog["seconds"] / 3600.0
    started = (worklog.get("started") or "")[:10]
    comment = (worklog.get("comment") or "").replace("\n", " ")[:COMMENT_LIMIT]
    return f"  {author}  {hours:.2f} h  {started}  {comment}"


def render_issue(record: dict, entry: dict) -> str:
    description = _truncate(record.get("description") or "", DESCRIPTION_LIMIT)
    lines = [
        f"issue_id: {entry['issue_id']}",
        f"source: {entry['source']}  tier: {entry['tier']}  human hours: {entry['human_hours']}",
        f"title: {record.get('title', '')}",
        "description:",
        description,
        "worklogs:",
        *[_worklog_line(worklog) for worklog in record.get("worklogs", [])],
    ]
    return "\n".join(lines)


def _ask_verdict(input_fn: Callable[[str], str]) -> str:
    while True:
        answer = input_fn(VERDICT_PROMPT).strip().lower()
        if answer in VERDICT_KEYS or answer in ("k", "q"):
            return answer


def _ask_reason(input_fn: Callable[[str], str]) -> str:
    while True:
        answer = input_fn(REASON_PROMPT).strip()
        if answer in {"1", "2", "3", "4", "5"}:
            return REASONS[int(answer) - 1]


def review(
    sample: list[dict],
    records_by_id: dict[str, dict],
    audit_path: Path,
    auditor: str,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    done = {row["issue_id"] for row in load_audit(audit_path)}
    total = len(sample)
    written = 0
    for position, entry in enumerate(sample, start=1):
        if entry["issue_id"] in done:
            continue
        output_fn(f"\n[{position}/{total}]")
        output_fn(render_issue(records_by_id[entry["issue_id"]], entry))
        answer = _ask_verdict(input_fn)
        if answer == "q":
            break
        if answer == "k":
            continue
        verdict = VERDICT_KEYS[answer]
        reason = "" if verdict == "ok" else _ask_reason(input_fn)
        note = input_fn(NOTE_PROMPT).strip()
        append_audit(
            {
                "issue_id": entry["issue_id"],
                "source": entry["source"],
                "tier": entry["tier"],
                "human_hours": entry["human_hours"],
                "n_worklogs": entry["n_worklogs"],
                "n_loggers": entry["n_loggers"],
                "verdict": verdict,
                "reason": reason,
                "note": note,
                "auditor": auditor,
                "audited_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            audit_path,
        )
        written += 1
    return written
