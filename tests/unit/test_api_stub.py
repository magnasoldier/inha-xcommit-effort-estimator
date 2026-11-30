import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.schemas import PredictRequest, strip_html

RESPONSE_KEYS = {
    "predicted_hours",
    "range_low",
    "range_high",
    "interval_level",
    "effort_tier",
    "oov_ratio",
    "confidence_warning",
    "extracted_signals",
    "model_version",
    "inference_ms",
}

JAVA_TRACE = (
    "java.lang.NullPointerException\n\tat a.B.c(B.java:1)\n\tat a.B.d(B.java:2)\n\tat a.B.e(B.java:3)"
)

VALID = {
    "title": "Fix login redirect loop",
    "description": "Users are sent back to the login page after sign in.",
    "issue_type": "Bug",
    "priority": "High",
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def post(client: TestClient, **overrides: object):
    return client.post("/api/predict", json={**VALID, **overrides})


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "model_version": "stub-0"}


def test_examples(client: TestClient) -> None:
    items = client.get("/api/examples").json()["examples"]
    assert [item["id"] for item in items] == ["xs", "s", "m", "l", "xl"]
    for item in items:
        PredictRequest(**{k: item[k] for k in ("title", "description", "issue_type", "priority")})


def test_valid_predict(client: TestClient) -> None:
    response = post(client)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == RESPONSE_KEYS
    assert body["range_low"] <= body["predicted_hours"] <= body["range_high"]
    assert body["effort_tier"] == "S"
    assert body["confidence_warning"] is None


def test_priority_omitted(client: TestClient) -> None:
    payload = {k: v for k, v in VALID.items() if k != "priority"}
    assert client.post("/api/predict", json=payload).status_code == 200


@pytest.mark.parametrize(
    "overrides",
    [
        {"title": "ab"},
        {"title": "<b>ab</b>"},
        {"title": "x" * 201},
        {"description": "x " * 10001},
        {"issue_type": "Epic"},
        {"priority": "P1"},
        {"source": "jira"},
    ],
)
def test_invalid_payload_is_422(client: TestClient, overrides: dict) -> None:
    assert post(client, **overrides).status_code == 422


def test_missing_title_is_422(client: TestClient) -> None:
    payload = {k: v for k, v in VALID.items() if k != "title"}
    assert client.post("/api/predict", json=payload).status_code == 422


def test_strip_html_removes_blocks_and_tags() -> None:
    assert strip_html("<SCRIPT>x()</SCRIPT>ok") == "ok"
    assert strip_html("<style>a{}</style><p>Fish &amp; chips</p>") == "Fish & chips"


def test_script_block_removed_from_description(client: TestClient) -> None:
    body = post(client, description="<script>alert(1)</script>Steps to reproduce the crash").json()
    assert body["extracted_signals"]["desc_word_count"] == 5


def test_empty_description_warning(client: TestClient) -> None:
    body = post(client, title="Fix the login redirect loop", description="").json()
    assert body["confidence_warning"] == "No description: the estimate uses the title only."


def test_very_little_text_warning(client: TestClient) -> None:
    body = post(client, title="Fix it", description="").json()
    assert body["confidence_warning"] == "Very little text: the estimate is unreliable."


def test_signals(client: TestClient) -> None:
    trace = post(client, description=JAVA_TRACE).json()
    assert trace["extracted_signals"]["has_stack_trace"] is True
    code = post(client, description="```x```").json()
    assert code["extracted_signals"]["has_code_block"] is True
    links = post(client, description="see https://a.example and https://b.example").json()
    assert links["extracted_signals"]["num_links"] == 2


def test_cors_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XCOMMIT_DEV_CORS", raising=False)
    headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    response = TestClient(create_app()).options("/api/predict", headers=headers)
    assert "access-control-allow-origin" not in response.headers


def test_cors_enabled_in_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XCOMMIT_DEV_CORS", "1")
    headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    response = TestClient(create_app()).options("/api/predict", headers=headers)
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
