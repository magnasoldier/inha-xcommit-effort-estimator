import pandas as pd

from data_pipeline.dedup import (
    dedup,
    drop_exact_duplicates,
    exact_key,
    near_duplicate_clusters,
    shingles,
)

BASE_WORDS = [
    "the",
    "scheduler",
    "crashes",
    "with",
    "a",
    "null",
    "pointer",
    "when",
    "the",
    "worker",
    "node",
    "restarts",
    "during",
    "a",
    "long",
    "running",
    "batch",
    "job",
    "and",
    "the",
    "retry",
    "queue",
    "is",
    "full",
    "so",
    "every",
    "pending",
    "task",
    "is",
    "lost",
    "and",
    "the",
    "operator",
    "has",
    "to",
    "resubmit",
    "the",
    "whole",
    "pipeline",
    "manually",
    "after",
    "checking",
    "the",
    "cluster",
    "state",
    "and",
    "the",
    "persisted",
    "offsets",
    "in",
    "the",
    "metadata",
    "store",
    "which",
    "sometimes",
    "are",
    "stale",
]

UNRELATED = "please add a dark colour theme to the settings dialog of the editor window"


def frame(rows):
    return pd.DataFrame(rows, columns=["issue_id", "source", "title", "description"])


def long_text(*replacements):
    words = list(BASE_WORDS)
    for position, word in replacements:
        words[position] = word
    return " ".join(words)


def test_exact_key_ignores_case_whitespace_and_markup():
    assert exact_key("Fix  NPE", "body") == exact_key("fix npe", "body")
    assert exact_key("t", "{code}x{code}") == exact_key("t", "```x```")


def test_drop_exact_duplicates_keeps_smallest_id_and_records_origin():
    df = frame(
        [
            ("a:2", "a", "Fix NPE", "same body here"),
            ("a:1", "a", "fix npe", "same  body here"),
            ("a:3", "a", "other", "different body"),
        ]
    )
    kept, dropped = drop_exact_duplicates(df)
    assert list(kept["issue_id"]) == ["a:1", "a:3"]
    assert list(dropped["issue_id"]) == ["a:2"]
    assert list(dropped["duplicate_of"]) == ["a:1"]


def test_one_word_difference_shares_cluster():
    df = frame(
        [
            ("a:1", "a", "Scheduler crash", long_text()),
            ("a:2", "a", "Scheduler crash", long_text((10, "banana"))),
        ]
    )
    assert near_duplicate_clusters(df).nunique() == 1


def test_unrelated_texts_do_not_share_cluster():
    df = frame(
        [
            ("a:1", "a", "Scheduler crash", long_text()),
            ("a:2", "a", "Add dark mode", UNRELATED),
        ]
    )
    assert near_duplicate_clusters(df).nunique() == 2


def test_transitive_union_uses_smallest_id():
    df = frame(
        [
            ("a:3", "a", "t", long_text((5, "banana"), (30, "mango"))),
            ("a:1", "a", "t", long_text()),
            ("a:2", "a", "t", long_text((5, "banana"))),
        ]
    )
    assert set(near_duplicate_clusters(df)) == {"a:1"}


def test_singleton_cluster_is_own_id():
    df = frame([("a:7", "a", "Only one", "completely unique issue text with enough words inside")])
    assert list(near_duplicate_clusters(df)) == ["a:7"]


def test_deterministic():
    df = frame(
        [
            ("a:1", "a", "Scheduler crash", long_text()),
            ("a:2", "a", "Scheduler crash", long_text((10, "banana"))),
            ("a:3", "a", "Add dark mode", UNRELATED),
        ]
    )
    first, _ = dedup(df)
    second, _ = dedup(df)
    assert list(first["cluster_id"]) == list(second["cluster_id"])


def test_dedup_stats():
    df = frame(
        [
            ("a:1", "a", "Scheduler crash", long_text()),
            ("a:2", "a", "Scheduler crash", long_text((10, "banana"))),
            ("a:4", "a", "scheduler  crash", long_text()),
            ("b:1", "b", "Add dark mode", UNRELATED),
        ]
    )
    result, stats = dedup(df)
    assert stats["rows_in"] == 4
    assert stats["exact_dropped"] == 1
    assert stats["rows_out"] == 3
    assert stats["clusters_multi"] == 1
    assert stats["rows_in_multi"] == 2
    assert stats["largest_cluster"] == 2
    assert stats["rows_out_by_source"] == {"a": 2, "b": 1}
    assert "cluster_id" in result.columns


def test_shingles_short_inputs():
    assert shingles(["a", "b"]) == {"a", "b"}
    assert shingles([]) == {""}
    assert shingles(["a", "b", "c", "d"]) == {"a b c", "b c d"}
