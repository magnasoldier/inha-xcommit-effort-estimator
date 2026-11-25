import gzip
import hashlib
import json

import pytest

from data_pipeline.collect import collect, read_raw, to_labeled_record, to_unlabeled_record
from data_pipeline.http import JiraClient
from data_pipeline.privacy import hash_author, is_bot, load_salt
from data_pipeline.raw_stats import stats, to_markdown
from data_pipeline.sources import SOURCES, SourceConfig


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self.payload = payload if payload is not None else {}
        self.headers = headers or {}

    def json(self) -> dict:
        return self.payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse] | None = None, handler=None):
        self.responses = list(responses or [])
        self.handler = handler
        self.calls: list[dict] = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        if self.handler is not None:
            return self.handler(url, params)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def make_client(session: FakeSession, **kwargs) -> tuple[JiraClient, list[float]]:
    sleeps: list[float] = []
    client = JiraClient(
        "https://example.org", session=session, sleep=sleeps.append, clock=lambda: 0.0, **kwargs
    )
    return client, sleeps


def test_rate_limit_waits_between_requests():
    session = FakeSession([FakeResponse(200, {"a": 1})])
    client, sleeps = make_client(session)
    client.get_json("/x")
    assert sleeps == []
    client.get_json("/x")
    assert sleeps == [1.0]


def test_retry_after_header_used():
    session = FakeSession([FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(200, {"ok": True})])
    client, sleeps = make_client(session)
    assert client.get_json("/x") == {"ok": True}
    assert 3 in sleeps


def test_gives_up_after_max_retries():
    session = FakeSession([FakeResponse(503)])
    client, _ = make_client(session, max_retries=2)
    with pytest.raises(RuntimeError, match="giving up"):
        client.get_json("/x")
    assert len(session.calls) == 3


def test_client_error_not_retried():
    session = FakeSession([FakeResponse(404)])
    client, _ = make_client(session)
    with pytest.raises(RuntimeError, match="404"):
        client.get_json("/x")
    assert len(session.calls) == 1


def test_is_bot():
    assert is_bot("githubbot", None)
    assert is_bot("x", "ASF GitHub Bot")
    assert is_bot("jenkins-ci", None)
    assert is_bot("hadoopqa", None)
    assert not is_bot("abbott", None)
    assert not is_bot("robert", None)
    assert not is_bot(None, None)


def test_hash_author_is_salted_and_short():
    assert hash_author("s", "alice") == hashlib.sha256(b"salice").hexdigest()[:12]
    assert hash_author("s", "alice") != hash_author("t", "alice")
    assert hash_author("s", None) is None


def test_load_salt_persists(tmp_path, monkeypatch):
    monkeypatch.delenv("XCOMMIT_AUTHOR_SALT", raising=False)
    first = load_salt(tmp_path)
    assert (tmp_path / "raw" / ".author_salt").exists()
    assert load_salt(tmp_path) == first
    monkeypatch.setenv("XCOMMIT_AUTHOR_SALT", "from-env")
    assert load_salt(tmp_path) == "from-env"


SOURCE = SourceConfig("demo", "https://example.org", "project = X", "project = X AND a", 1000)


def make_issue(index: int, worklog_total: int = 0, embedded: int = 0, author: dict | None = None) -> dict:
    worklog_author = author or {"name": "alice", "key": "alice", "displayName": "Alice Smith"}
    entries = [
        {
            "author": worklog_author,
            "timeSpentSeconds": 3600,
            "started": "2020-01-01T00:00:00.000+0000",
            "comment": "work",
            "id": str(n),
        }
        for n in range(embedded)
    ]
    return {
        "key": f"X-{index}",
        "fields": {
            "summary": f"title {index}",
            "description": "some description",
            "issuetype": {"name": "Bug"},
            "priority": {"name": "Major"},
            "project": {"key": "X"},
            "created": "2020-01-01T00:00:00.000+0000",
            "resolutiondate": "2020-01-02T00:00:00.000+0000",
            "resolution": {"name": "Fixed"},
            "status": {"name": "Closed"},
            "labels": ["l1"],
            "components": [{"name": "core"}],
            "issuelinks": [{}],
            "subtasks": [],
            "worklog": {"total": worklog_total, "maxResults": 20, "worklogs": entries},
        },
    }


def search_session(total: int, extra_worklogs: list[dict] | None = None, worklog_total: int = 1):
    def handler(url, params):
        if url.endswith("/worklog"):
            return FakeResponse(200, {"worklogs": extra_worklogs or []})
        start = params["startAt"]
        stop = min(start + params["maxResults"], total)
        issues = [make_issue(i, worklog_total=worklog_total, embedded=1) for i in range(start, stop)]
        return FakeResponse(200, {"total": total, "issues": issues})

    return FakeSession(handler=handler)


def count_lines(path) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def test_labeled_record_has_no_personal_data():
    author = {"name": "alice", "key": "alice", "displayName": "Alice Smith", "emailAddress": "a@x.org"}
    bot = {"name": "githubbot", "key": "githubbot", "displayName": "ASF GitHub Bot"}
    human_issue = make_issue(1, worklog_total=1, embedded=1, author=author)
    bot_issue = make_issue(2, worklog_total=1, embedded=1, author=bot)
    worklogs = human_issue["fields"]["worklog"]["worklogs"] + bot_issue["fields"]["worklog"]["worklogs"]
    record = to_labeled_record("demo", human_issue, worklogs, "salt")
    serialized = json.dumps(record)
    for forbidden in ("alice", "Alice Smith", "a@x.org"):
        assert forbidden not in serialized
    assert record["worklogs"][1]["author_bot_name"] == "githubbot"
    assert record["worklogs"][0]["author_bot_name"] is None


def test_collect_paginates_and_writes_all(tmp_path):
    client, _ = make_client(search_session(250))
    written = collect(client, SOURCE, "labeled", tmp_path, None)
    out = tmp_path / "raw" / "demo"
    checkpoint = json.loads((out / "labeled.checkpoint.json").read_text())
    assert written == 250
    assert count_lines(out / "labeled.jsonl.gz") == 250
    assert checkpoint["done"] is True
    assert checkpoint["start_at"] == 250


def test_collect_resumes_from_checkpoint(tmp_path):
    out = tmp_path / "raw" / "demo"
    out.mkdir(parents=True)
    (out / "labeled.checkpoint.json").write_text(
        json.dumps({"start_at": 100, "total": 250, "done": False, "updated": "x"})
    )
    session = search_session(250)
    client, _ = make_client(session)
    collect(client, SOURCE, "labeled", tmp_path, None)
    assert session.calls[0]["params"]["startAt"] == 100


def test_collect_skips_completed(tmp_path):
    session = search_session(50)
    client, _ = make_client(session)
    collect(client, SOURCE, "labeled", tmp_path, None)
    calls_before = len(session.calls)
    assert collect(client, SOURCE, "labeled", tmp_path, None) == 0
    assert len(session.calls) == calls_before


def test_collect_respects_limit(tmp_path):
    client, _ = make_client(search_session(250))
    assert collect(client, SOURCE, "labeled", tmp_path, 120) == 120
    assert count_lines(tmp_path / "raw" / "demo" / "labeled.jsonl.gz") == 120


def test_collect_fetches_extra_worklogs(tmp_path):
    extra = [{"author": {"name": "bob"}, "timeSpentSeconds": 60, "started": "s", "comment": None}] * 25
    session = search_session(1, extra_worklogs=extra, worklog_total=25)
    client, _ = make_client(session)
    collect(client, SOURCE, "labeled", tmp_path, None)
    worklog_calls = [call for call in session.calls if call["url"].endswith("/worklog")]
    assert len(worklog_calls) == 1
    record = next(read_raw(tmp_path / "raw" / "demo" / "labeled.jsonl.gz"))
    assert len(record["worklogs"]) == 25
    assert record["worklog_total"] == 25


def test_unlabeled_record_keys():
    record = to_unlabeled_record("demo", make_issue(1))
    assert set(record) == {"source", "issue_id", "title", "description", "issue_type"}


def test_collect_unlabeled_writes_minimal_records(tmp_path):
    client, _ = make_client(search_session(30))
    collect(client, SOURCE, "unlabeled", tmp_path, None)
    record = next(read_raw(tmp_path / "raw" / "demo" / "unlabeled.jsonl.gz"))
    assert set(record) == {"source", "issue_id", "title", "description", "issue_type"}


def test_read_raw_dedups_keeping_last(tmp_path):
    path = tmp_path / "x.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"issue_id": "demo:X-1", "title": "a"}) + "\n")
        handle.write(json.dumps({"issue_id": "demo:X-2", "title": "z"}) + "\n")
        handle.write(json.dumps({"issue_id": "demo:X-1", "title": "b"}) + "\n")
    records = list(read_raw(path))
    assert [record["title"] for record in records] == ["b", "z"]


def test_raw_stats_counts(tmp_path):
    def record(key: str, worklogs: list[tuple[str | None, int]]) -> dict:
        return {
            "issue_id": f"demo:{key}",
            "worklogs": [
                {"author_hash": "h", "author_bot_name": bot, "seconds": seconds} for bot, seconds in worklogs
            ],
        }

    out = tmp_path / "raw" / "demo"
    out.mkdir(parents=True)
    records = [
        record("X-1", [(None, 3600), (None, 1800)]),
        record("X-2", [(None, 7200), ("githubbot", 3600)]),
        record("X-3", [("githubbot", 3600)]),
    ]
    with gzip.open(out / "labeled.jsonl.gz", "wt", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item) + "\n")
    rows = stats(tmp_path)
    assert rows == [
        {
            "source": "demo",
            "mode": "labeled",
            "issues": 3,
            "issues_with_human_time": 2,
            "median_human_hours": 1.75,
            "bot_worklog_share": 0.364,
        }
    ]
    assert "| demo | labeled | 3 | 2 | 1.75 | 0.364 |" in to_markdown(rows)


def test_apache_labeled_query_excludes_bot_authors():
    assert "worklogAuthor not in (githubbot, jira-bot)" in SOURCES["apache"].labeled_jql
