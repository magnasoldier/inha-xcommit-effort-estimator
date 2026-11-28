from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from data_pipeline.audit.review import review
from data_pipeline.audit.sampling import SAMPLE_SEED, draw_sample
from data_pipeline.audit.store import load_audit, load_sample, save_sample
from data_pipeline.audit.summary import summarize, to_markdown
from data_pipeline.collect import read_raw
from xcommit_core.tiers import TIERS


def _load_records(data_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted((data_dir / "raw").glob("*/labeled.jsonl.gz")):
        records.extend(read_raw(path))
    return records


def _print_counts(sample: list[dict]) -> None:
    counts = Counter((entry["source"], entry["tier"]) for entry in sample)
    for source in sorted({entry["source"] for entry in sample}):
        cells = " ".join(f"{tier}={counts.get((source, tier), 0)}" for tier in TIERS)
        total = sum(counts.get((source, tier), 0) for tier in TIERS)
        print(f"{source}: total={total} {cells}")


def _command_sample(args: argparse.Namespace) -> int:
    sample_path = args.data_dir / "audit" / "sample.jsonl"
    if sample_path.exists() and not args.force:
        print(f"{sample_path} exists; the sample is frozen. Use --force to overwrite.", file=sys.stderr)
        return 1
    sample = draw_sample(_load_records(args.data_dir), per_source=args.per_source, seed=SAMPLE_SEED)
    save_sample(sample, sample_path)
    _print_counts(sample)
    return 0


def _command_review(args: argparse.Namespace) -> int:
    sample = load_sample(args.data_dir / "audit" / "sample.jsonl")
    records_by_id = {record["issue_id"]: record for record in _load_records(args.data_dir)}
    written = review(sample, records_by_id, args.data_dir / "audit" / "audit.csv", args.auditor)
    print(f"rows written this session: {written}")
    return 0


def _command_summary(args: argparse.Namespace) -> int:
    rows = load_audit(args.data_dir / "audit" / "audit.csv")
    print(to_markdown(summarize(rows)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.audit")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    sample_parser = commands.add_parser("sample", parents=[common])
    sample_parser.add_argument("--per-source", type=int, default=100)
    sample_parser.add_argument("--force", action="store_true")
    sample_parser.set_defaults(handler=_command_sample)
    review_parser = commands.add_parser("review", parents=[common])
    review_parser.add_argument("--auditor", required=True)
    review_parser.set_defaults(handler=_command_review)
    summary_parser = commands.add_parser("summary", parents=[common])
    summary_parser.set_defaults(handler=_command_summary)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
