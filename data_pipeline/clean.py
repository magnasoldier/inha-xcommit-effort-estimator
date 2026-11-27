import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_pipeline.collect import read_raw
from xcommit_core.enums import canonical_issue_type, canonical_priority
from xcommit_core.text import normalize_text
from xcommit_core.tokenizer import preprocess

KEPT_RESOLUTIONS = frozenset({"Fixed", "Done"})
MIN_HOURS = 0.25
MAX_HOURS = 80.0
MIN_DESCRIPTION_WORDS = 5
MIN_LETTERS_FOR_LANGUAGE_CHECK = 20
MIN_ASCII_LETTER_SHARE = 0.9
MIN_TOKENS_FOR_STOPWORD_CHECK = 15
MIN_STOPWORD_HITS = 1
DROPPED_EXAMPLES_PER_STEP = 3
EXAMPLE_MARKERS = ("[STACK_TRACE]", "[CODE_BLOCK]", "[URL]", "[PATH]", "[VER]")
EXAMPLE_TEXT_CHARS = 300
EXAMPLE_TOKENS = 25
FUNNEL_SOURCES = ("mariadb", "atlassian", "apache")
TIER_EDGES = (2, 4, 8, 24)
TIER_NAMES = ("XS", "S", "M", "L", "XL")
ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "to",
        "in",
        "of",
        "and",
        "or",
        "when",
        "on",
        "for",
        "with",
        "it",
        "not",
        "this",
        "that",
        "be",
        "if",
    }
)

Row = dict


def human_worklogs(record: dict) -> list[dict]:
    return [worklog for worklog in record["worklogs"] if worklog["author_bot_name"] is None]


def human_hours(record: dict) -> float:
    return sum(worklog["seconds"] or 0 for worklog in human_worklogs(record)) / 3600


def is_probably_english(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < MIN_LETTERS_FOR_LANGUAGE_CHECK:
        return True
    ascii_share = sum(char.isascii() for char in letters) / len(letters)
    if ascii_share < MIN_ASCII_LETTER_SHARE:
        return False
    tokens = text.lower().split()
    if len(tokens) < MIN_TOKENS_FOR_STOPWORD_CHECK:
        return True
    return sum(token in ENGLISH_STOPWORDS for token in tokens) >= MIN_STOPWORD_HITS


def to_row(record: dict) -> Row:
    worklogs = human_worklogs(record)
    return {
        "issue_id": record["issue_id"],
        "source": record["source"],
        "project": record["project"],
        "title": record["title"],
        "description": record["description"],
        "issue_type": canonical_issue_type(record["issue_type"]),
        "priority": canonical_priority(record["priority"]),
        "raw_issue_type": record["issue_type"],
        "raw_priority": record["priority"],
        "resolution": record["resolution"],
        "hours": round(human_hours(record), 4),
        "created": record["created"],
        "n_worklogs": len(worklogs),
        "n_loggers": len({w["author_hash"] for w in worklogs if w["author_hash"] is not None}),
    }


def description_word_count(row: Row) -> int:
    return len(normalize_text(row["description"]).split())


def combined_text_is_english(row: Row) -> bool:
    return is_probably_english(normalize_text(row["title"] + " " + row["description"]))


FILTERS: list[tuple[str, Callable[[Row], bool]]] = [
    ("has_human_time", lambda row: row["hours"] > 0),
    ("resolution_fixed_or_done", lambda row: row["resolution"] in KEPT_RESOLUTIONS),
    ("issue_type_kept", lambda row: row["issue_type"] is not None),
    ("hours_0.25_to_80", lambda row: MIN_HOURS <= row["hours"] <= MAX_HOURS),
    ("description_5_words", lambda row: description_word_count(row) >= MIN_DESCRIPTION_WORDS),
    ("english", combined_text_is_english),
]


@dataclass
class FunnelStep:
    name: str
    counts: dict[str, int]
    total: int


def funnel_step(name: str, rows: list[Row]) -> FunnelStep:
    counts = Counter(row["source"] for row in rows)
    return FunnelStep(name, dict(sorted(counts.items())), len(rows))


def run_cleaning(
    records: Iterable[dict],
) -> tuple[pd.DataFrame, list[FunnelStep], dict[str, list[dict]]]:
    rows = sorted((to_row(record) for record in records), key=lambda row: row["issue_id"])
    steps = [funnel_step("collected", rows)]
    dropped_examples: dict[str, list[dict]] = {}
    for name, predicate in FILTERS:
        kept = [row for row in rows if predicate(row)]
        kept_ids = {row["issue_id"] for row in kept}
        dropped = [row for row in rows if row["issue_id"] not in kept_ids]
        dropped_examples[name] = dropped[:DROPPED_EXAMPLES_PER_STEP]
        rows = kept
        steps.append(funnel_step(name, rows))
    return pd.DataFrame(rows), steps, dropped_examples


def funnel_markdown(steps: list[FunnelStep]) -> str:
    header = ["step", *FUNNEL_SOURCES, "total", "kept % of collected"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    collected = steps[0].total
    for step in steps:
        counts = [str(step.counts.get(source, 0)) for source in FUNNEL_SOURCES]
        share = f"{100 * step.total / collected:.1f}" if collected else "0.0"
        lines.append("| " + " | ".join([step.name, *counts, str(step.total), share]) + " |")
    return "\n".join(lines)


def tier_of(hours: float) -> str:
    for edge, name in zip(TIER_EDGES, TIER_NAMES, strict=False):
        if hours < edge:
            return name
    return TIER_NAMES[-1]


def hours_summary_markdown(frame: pd.DataFrame) -> str:
    header = ["source", "n", "median h", "mean h", *[f"{name} %" for name in TIER_NAMES]]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for source, group in frame.groupby("source", sort=True):
        tiers = group["hours"].map(tier_of)
        shares = [f"{100 * (tiers == name).mean():.1f}" for name in TIER_NAMES]
        cells = [str(source), str(len(group)), f"{group['hours'].median():.2f}"]
        cells += [f"{group['hours'].mean():.2f}", *shares]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def text_examples(frame: pd.DataFrame) -> list[dict]:
    examples = []
    normalized = [normalize_text(text) for text in frame["description"]]
    for marker in EXAMPLE_MARKERS:
        for position, text in enumerate(normalized):
            if marker in text:
                row = frame.iloc[position]
                raw = row["description"]
                examples.append(
                    {
                        "marker": marker,
                        "issue_id": row["issue_id"],
                        "raw": raw[:EXAMPLE_TEXT_CHARS],
                        "normalized": text[:EXAMPLE_TEXT_CHARS],
                        "tokens": preprocess(raw)[:EXAMPLE_TOKENS],
                    }
                )
                break
    return examples


def read_all_labeled(data_dir: Path) -> Iterator[dict]:
    for path in sorted((data_dir / "raw").glob("*/labeled.jsonl.gz")):
        yield from read_raw(path)


def format_dropped(dropped: dict[str, list[dict]]) -> str:
    lines = []
    for name, rows in dropped.items():
        lines.append(f"{name}:")
        lines.extend(
            f"  {row['issue_id']} hours={row['hours']} resolution={row['resolution']} "
            f"type={row['raw_issue_type']}"
            for row in rows
        )
    return "\n".join(lines)


def format_examples(examples: list[dict]) -> str:
    blocks = []
    for example in examples:
        blocks.append(
            f"[{example['marker']}] {example['issue_id']}\n"
            f"raw: {example['raw']!r}\n"
            f"normalized: {example['normalized']!r}\n"
            f"tokens: {example['tokens']}"
        )
    return "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.clean")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    frame, steps, dropped = run_cleaning(read_all_labeled(args.data_dir))
    output = args.data_dir / "interim" / "clean.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(funnel_markdown(steps))
    print()
    print(hours_summary_markdown(frame))
    print()
    print(format_dropped(dropped))
    print()
    print(format_examples(text_examples(frame)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
