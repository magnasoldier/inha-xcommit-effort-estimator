import argparse
import gzip
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from data_pipeline.http import JiraClient
from data_pipeline.privacy import hash_author, is_bot, load_salt
from data_pipeline.sources import LABELED_FIELDS, SOURCES, UNLABELED_FIELDS, SourceConfig

PAGE_SIZE = 100
ORDER_BY = " ORDER BY key ASC"

logger = logging.getLogger(__name__)

Mode = Literal["labeled", "unlabeled"]


def to_worklog_record(worklog: dict, salt: str) -> dict:
    author = worklog.get("author") or {}
    name = author.get("name")
    bot = is_bot(name, author.get("displayName"))
    return {
        "author_hash": hash_author(salt, name),
        "author_bot_name": name if bot else None,
        "seconds": worklog.get("timeSpentSeconds"),
        "started": worklog.get("started"),
        "comment": worklog.get("comment") or "",
    }


def to_labeled_record(source: str, issue: dict, worklogs: list[dict], salt: str) -> dict:
    fields = issue["fields"]
    key = issue["key"]
    priority = fields.get("priority")
    resolution = fields.get("resolution")
    return {
        "source": source,
        "issue_id": f"{source}:{key}",
        "key": key,
        "project": fields["project"]["key"],
        "title": fields.get("summary") or "",
        "description": fields.get("description") or "",
        "issue_type": fields["issuetype"]["name"],
        "priority": priority["name"] if priority else None,
        "status": fields["status"]["name"],
        "resolution": resolution["name"] if resolution else None,
        "created": fields.get("created"),
        "resolved": fields.get("resolutiondate"),
        "labels": list(fields.get("labels") or []),
        "components": [component["name"] for component in fields.get("components") or []],
        "n_issuelinks": len(fields.get("issuelinks") or []),
        "n_subtasks": len(fields.get("subtasks") or []),
        "worklogs": [to_worklog_record(worklog, salt) for worklog in worklogs],
        "worklog_total": len(worklogs),
    }


def to_unlabeled_record(source: str, issue: dict) -> dict:
    fields = issue["fields"]
    return {
        "source": source,
        "issue_id": f"{source}:{issue['key']}",
        "title": fields.get("summary") or "",
        "description": fields.get("description") or "",
        "issue_type": fields["issuetype"]["name"],
    }


def embedded_worklogs(issue: dict) -> tuple[list[dict], int]:
    block = issue["fields"].get("worklog") or {}
    worklogs = block.get("worklogs") or []
    return worklogs, block.get("total", len(worklogs))


def issue_worklogs(client: JiraClient, issue: dict) -> list[dict]:
    worklogs, total = embedded_worklogs(issue)
    if total > len(worklogs):
        return client.worklogs(issue["key"])
    return worklogs


def read_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_checkpoint(path: Path, start_at: int, total: int, done: bool) -> None:
    payload = {
        "start_at": start_at,
        "total": total,
        "done": done,
        "updated": datetime.now(UTC).isoformat(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def append_records(path: Path, records: list[dict]) -> None:
    with gzip.open(path, "at", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect(
    client: JiraClient,
    source: SourceConfig,
    mode: Mode,
    data_dir: Path,
    limit: int | None,
    fresh: bool = False,
) -> int:
    out_dir = data_dir / "raw" / source.name
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{mode}.jsonl.gz"
    checkpoint_path = out_dir / f"{mode}.checkpoint.json"
    if fresh:
        output_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
    checkpoint = read_checkpoint(checkpoint_path)
    if checkpoint is not None and checkpoint["done"]:
        logger.info("%s %s already complete", source.name, mode)
        return 0
    if mode == "unlabeled" and limit is None:
        limit = source.unlabeled_limit
    if mode == "labeled":
        jql, fields = source.labeled_jql + ORDER_BY, LABELED_FIELDS
        salt = load_salt(data_dir)
    else:
        jql, fields = source.unlabeled_jql + ORDER_BY, UNLABELED_FIELDS
        salt = ""
    start_at = checkpoint["start_at"] if checkpoint else 0
    total: int | None = checkpoint["total"] if checkpoint else None
    written = 0
    while limit is None or start_at < limit:
        if total is not None and start_at >= total:
            break
        page = client.search(jql, fields, start_at, PAGE_SIZE)
        total = page["total"]
        issues = page["issues"]
        if not issues:
            write_checkpoint(checkpoint_path, start_at, total, True)
            break
        if limit is not None:
            issues = issues[: limit - start_at]
        if mode == "labeled":
            records = [
                to_labeled_record(source.name, issue, issue_worklogs(client, issue), salt) for issue in issues
            ]
        else:
            records = [to_unlabeled_record(source.name, issue) for issue in issues]
        append_records(output_path, records)
        written += len(records)
        start_at += len(records)
        write_checkpoint(checkpoint_path, start_at, total, start_at >= total)
        logger.info("%s %s %d/%d", source.name, mode, start_at, total)
        if start_at >= total:
            break
    return written


def read_raw(path: Path) -> Iterator[dict]:
    records: dict[str, dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["issue_id"]] = record
    yield from records.values()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.collect")
    parser.add_argument("--source", required=True, choices=[*SOURCES, "all"])
    parser.add_argument("--mode", required=True, choices=["labeled", "unlabeled"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    names = list(SOURCES) if args.source == "all" else [args.source]
    for name in names:
        source = SOURCES[name]
        client = JiraClient(source.base_url)
        written = collect(client, source, args.mode, args.data_dir, args.limit, args.fresh)
        logger.info("%s %s wrote %d records", name, args.mode, written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
