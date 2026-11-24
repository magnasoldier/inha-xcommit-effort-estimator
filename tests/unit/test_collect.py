import hashlib

import pytest

from data_pipeline.http import JiraClient
from data_pipeline.privacy import hash_author, is_bot, load_salt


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
