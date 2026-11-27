import pandas as pd
import pytest

from data_pipeline.clean import (
    FILTERS,
    funnel_markdown,
    human_hours,
    human_worklogs,
    is_probably_english,
    run_cleaning,
    text_examples,
    to_row,
)

GOOD_DESCRIPTION = "The server crashes when the user opens the settings page after login."


def worklog(seconds=3600, bot=None, author="aaaaaaaaaaaa"):
    return {
        "author_hash": author,
        "author_bot_name": bot,
        "seconds": seconds,
        "started": "2020-01-01T00:00:00.000+0000",
        "comment": "",
    }


def record(issue_id="mariadb:X-1", **overrides):
    base = {
        "source": issue_id.split(":")[0],
        "issue_id": issue_id,
        "key": issue_id.split(":")[1],
        "project": "X",
        "title": "Crash on settings page",
        "description": GOOD_DESCRIPTION,
        "issue_type": "Bug",
        "priority": "Major",
        "status": "Closed",
        "resolution": "Fixed",
        "created": "2020-01-01T00:00:00.000+0000",
        "resolved": "2020-01-02T00:00:00.000+0000",
        "labels": [],
        "components": [],
        "n_issuelinks": 0,
        "n_subtasks": 0,
        "worklogs": [worklog(7200)],
        "worklog_total": 1,
    }
    base.update(overrides)
    return base


def test_human_hours_ignores_bot_worklogs():
    rec = record(worklogs=[worklog(3600), worklog(7200, bot="jira-bot")])
    assert len(human_worklogs(rec)) == 1
    assert human_hours(rec) == 1.0


def test_to_row_keeps_raw_text_and_canonical_enums():
    description = "{code}x = 1{code} see https://example.com/a/b/c"
    row = to_row(
        record(
            description=description,
            issue_type="New Feature",
            priority="Major",
            worklogs=[worklog(3600, author="a"), worklog(1800, author="b"), worklog(60, author="a")],
        )
    )
    assert row["description"] == description
    assert row["issue_type"] == "Feature"
    assert row["priority"] == "Medium"
    assert row["raw_issue_type"] == "New Feature"
    assert row["raw_priority"] == "Major"
    assert row["hours"] == round(5460 / 3600, 4)
    assert row["n_worklogs"] == 3
    assert row["n_loggers"] == 2


BAD_RECORDS = {
    "has_human_time": {"worklogs": [worklog(7200, bot="jira-bot")]},
    "resolution_fixed_or_done": {"resolution": "Won't Fix"},
    "issue_type_kept": {"issue_type": "Epic"},
    "hours_0.25_to_80": {"worklogs": [worklog(60)]},
    "description_5_words": {"description": "too short"},
    "english": {
        "title": "Ошибка при открытии страницы",
        "description": "Сервер падает при открытии страницы настроек после входа пользователя",
    },
}


@pytest.mark.parametrize("step_name", [name for name, _ in FILTERS])
def test_each_filter_drops_its_target_and_keeps_good_row(step_name):
    predicate = dict(FILTERS)[step_name]
    assert predicate(to_row(record()))
    assert not predicate(to_row(record(**BAD_RECORDS[step_name])))


def test_run_cleaning_funnel_is_monotonic_and_ordered():
    records = [record("mariadb:X-2"), record("apache:Y-1")]
    records += [record(f"mariadb:Z-{i}", **bad) for i, bad in enumerate(BAD_RECORDS.values())]
    frame, steps, dropped = run_cleaning(records)
    assert steps[0].name == "collected"
    assert [step.name for step in steps[1:]] == [name for name, _ in FILTERS]
    sources = {source for step in steps for source in step.counts}
    for source in sources:
        series = [step.counts.get(source, 0) for step in steps]
        assert series == sorted(series, reverse=True)
    assert list(frame["issue_id"]) == ["apache:Y-1", "mariadb:X-2"]
    assert all(len(rows) == 1 for rows in dropped.values())
    assert steps[-1].total == 2


def test_english_sentence_is_english():
    assert is_probably_english("The server is not able to start when it runs in a container")


def test_russian_sentence_is_not_english():
    assert not is_probably_english("Сервер падает при открытии страницы настроек пользователя")


def test_mostly_markers_are_too_short_to_judge():
    assert is_probably_english("[CODE_BLOCK] [STACK_TRACE]")


def test_short_ascii_technical_text_is_english():
    assert is_probably_english("Implement set(double alpha, Matrix B) for dense matrices")


def test_long_latin_text_without_english_stopwords_is_not_english():
    assert not is_probably_english(
        "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod "
        "tempor incididunt ut labore et dolore magna aliqua"
    )


def test_text_examples_returns_present_markers_only():
    frame = pd.DataFrame(
        [
            {"issue_id": "a:1", "description": "plain words only here"},
            {"issue_id": "a:2", "description": "see https://example.com/x for details"},
            {"issue_id": "a:3", "description": "{code}\nfoo()\n{code} broken"},
        ]
    )
    examples = text_examples(frame)
    assert [example["marker"] for example in examples] == ["[CODE_BLOCK]", "[URL]"]
    by_marker = {example["marker"]: example for example in examples}
    assert by_marker["[URL]"]["issue_id"] == "a:2"
    assert "[URL]" in by_marker["[URL]"]["normalized"]
    assert "[URL]" in by_marker["[URL]"]["tokens"]


def test_funnel_markdown_has_row_per_step():
    _, steps, _ = run_cleaning([record("mariadb:X-1"), record("apache:Y-1")])
    lines = funnel_markdown(steps).splitlines()
    assert len(lines) == 2 + len(steps)
    assert lines[2].endswith("| 100.0 |")
