from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import pandas as pd

from xcommit_core.enums import canonical_issue_type, canonical_priority
from xcommit_core.text import normalize_text

KEPT_RESOLUTIONS = frozenset({"Fixed", "Done"})
MIN_HOURS = 0.25
MAX_HOURS = 80.0
MIN_DESCRIPTION_WORDS = 5
MIN_LETTERS_FOR_LANGUAGE_CHECK = 20
MIN_ASCII_LETTER_SHARE = 0.9
MIN_STOPWORD_HITS = 2
DROPPED_EXAMPLES_PER_STEP = 3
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
    stopword_hits = sum(token in ENGLISH_STOPWORDS for token in text.lower().split())
    return ascii_share >= MIN_ASCII_LETTER_SHARE and stopword_hits >= MIN_STOPWORD_HITS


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
