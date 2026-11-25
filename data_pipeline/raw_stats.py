import argparse
import statistics
from pathlib import Path

from data_pipeline.collect import read_raw

MODES = ("labeled", "unlabeled")
SECONDS_PER_HOUR = 3600


def labeled_stats(path: Path) -> dict:
    issues = 0
    human_hours: list[float] = []
    bot_seconds = 0
    all_seconds = 0
    for record in read_raw(path):
        issues += 1
        human_seconds = 0
        for worklog in record["worklogs"]:
            seconds = worklog["seconds"] or 0
            all_seconds += seconds
            if worklog["author_bot_name"] is not None:
                bot_seconds += seconds
            else:
                human_seconds += seconds
        if human_seconds > 0:
            human_hours.append(human_seconds / SECONDS_PER_HOUR)
    return {
        "issues": issues,
        "issues_with_human_time": len(human_hours),
        "median_human_hours": round(statistics.median(human_hours), 2) if human_hours else None,
        "bot_worklog_share": round(bot_seconds / all_seconds, 3) if all_seconds else None,
    }


def stats(data_dir: Path) -> list[dict]:
    rows: list[dict] = []
    raw_dir = data_dir / "raw"
    if not raw_dir.exists():
        return rows
    for source_dir in sorted(path for path in raw_dir.iterdir() if path.is_dir()):
        for mode in MODES:
            path = source_dir / f"{mode}.jsonl.gz"
            if not path.exists():
                continue
            row = {"source": source_dir.name, "mode": mode}
            if mode == "labeled":
                row.update(labeled_stats(path))
            else:
                row["issues"] = sum(1 for _ in read_raw(path))
            rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    columns = [
        "source",
        "mode",
        "issues",
        "issues_with_human_time",
        "median_human_hours",
        "bot_worklog_share",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        cells = ["" if row.get(column) is None else str(row[column]) for column in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.raw_stats")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    print(to_markdown(stats(args.data_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
