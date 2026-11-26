import gzip
import json

import pytest

from data_pipeline.collect import to_labeled_record, to_unlabeled_record
from data_pipeline.validate_raw import main, validate_file, validate_record

ISSUE = {
    "key": "X-1",
    "fields": {
        "summary": "title",
        "description": "some description",
        "issuetype": {"name": "Bug"},
        "priority": {"name": "Major"},
        "project": {"key": "X"},
        "created": "2020-01-01T00:00:00.000+0000",
        "resolutiondate": "2020-01-02T00:00:00.000+0000",
        "resolution": {"name": "Fixed"},
        "status": {"name": "Closed"},
        "labels": [],
        "components": [],
        "issuelinks": [],
        "subtasks": [],
    },
}
WORKLOG = {
    "author": {"name": "alice", "displayName": "Alice"},
    "timeSpentSeconds": 3600,
    "started": "2020-01-01T00:00:00.000+0000",
    "comment": "work",
}


def labeled() -> dict:
    return to_labeled_record("mariadb", ISSUE, [WORKLOG], "salt")


def unlabeled() -> dict:
    return to_unlabeled_record("mariadb", ISSUE)


def drop_labels(record: dict) -> None:
    del record["labels"]


def bad_issue_id(record: dict) -> None:
    record["issue_id"] = "mariadb:bad"


def wrong_source(record: dict) -> None:
    record["source"] = "apache"


def blank_title(record: dict) -> None:
    record["title"] = "   "


def empty_issue_type(record: dict) -> None:
    record["issue_type"] = ""


def drop_worklog_key(record: dict) -> None:
    del record["worklogs"][0]["comment"]


def negative_seconds(record: dict) -> None:
    record["worklogs"][0]["seconds"] = -5


def malformed_author_hash(record: dict) -> None:
    record["worklogs"][0]["author_hash"] = "XYZ"


def wrong_total(record: dict) -> None:
    record["worklog_total"] = 7


def empty_worklogs(record: dict) -> None:
    record["worklogs"] = []
    record["worklog_total"] = 0


CASES = [
    ("keys_mismatch", drop_labels),
    ("bad_issue_id", bad_issue_id),
    ("source_mismatch", wrong_source),
    ("empty_title", blank_title),
    ("bad_issue_type", empty_issue_type),
    ("worklog_keys_mismatch", drop_worklog_key),
    ("bad_seconds", negative_seconds),
    ("bad_author_hash", malformed_author_hash),
    ("worklog_total_mismatch", wrong_total),
    ("no_worklogs", empty_worklogs),
]


def write_gzip(path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_valid_records():
    assert validate_record(labeled(), "labeled") == []
    assert validate_record(unlabeled(), "unlabeled") == []


@pytest.mark.parametrize(("code", "mutate"), CASES)
def test_each_problem_code(code, mutate):
    record = labeled()
    mutate(record)
    assert code in validate_record(record, "labeled")


def test_two_problems_listed_once():
    record = labeled()
    record["title"] = ""
    record["worklogs"][0]["seconds"] = -1
    record["worklogs"].append(dict(record["worklogs"][0]))
    record["worklog_total"] = 2
    assert sorted(validate_record(record, "labeled")) == ["bad_seconds", "empty_title"]


def test_validate_file_dedups_and_counts(tmp_path):
    invalid = unlabeled()
    invalid["title"] = ""
    other = to_unlabeled_record("mariadb", {**ISSUE, "key": "X-2"})
    path = tmp_path / "unlabeled.jsonl.gz"
    write_gzip(path, [unlabeled(), invalid, other])
    report = validate_file(path, "unlabeled")
    assert report.records == 2
    assert report.invalid == 1
    assert report.problems["empty_title"] == 1


def test_main_exit_codes(tmp_path):
    path = tmp_path / "raw" / "mariadb" / "unlabeled.jsonl.gz"
    write_gzip(path, [unlabeled()])
    assert main(["--data-dir", str(tmp_path)]) == 0
    bad = unlabeled()
    bad["title"] = ""
    write_gzip(path, [bad])
    assert main(["--data-dir", str(tmp_path)]) == 1
