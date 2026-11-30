import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.predictor import ModelPredictor
from ml.config import TrainConfig
from ml.train import run_training
from xcommit_core.features import SOURCES

WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]
TIERS = {"XS", "S", "M", "L", "XL"}
BASE = {"title": "Fix login crash in database", "description": "query timeout", "issue_type": "Bug"}


def make_frame(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        words = rng.choice(WORDS, size=6)
        rows.append(
            {
                "issue_id": f"X-{seed}-{index:04d}",
                "source": SOURCES[index % 3],
                "project": "P",
                "title": " ".join(words[:3]),
                "description": " ".join(words) + " see https://example.org/a",
                "issue_type": ["Bug", "Task"][index % 2],
                "priority": ["High", "Low", "Medium"][index % 3],
                "hours": float(np.exp(rng.uniform(np.log(0.5), np.log(30)))),
                "tier": "S",
                "created": "2020-01-01",
                "cluster_id": index,
                "n_worklogs": 1,
                "n_loggers": 1,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    root = tmp_path_factory.mktemp("edge")
    processed = root / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_frame(80, 1).to_parquet(processed / "train.parquet")
    make_frame(40, 2).to_parquet(processed / "val.parquet")
    config = TrainConfig(
        name="edge",
        model="nn_v2_cnn",
        embed_dim=8,
        hidden_dim=16,
        filters=8,
        batch_size=16,
        max_epochs=1,
        min_freq=1,
        seed=7,
    )
    run_training(config, data_dir=root / "data", runs_dir=root / "runs", log_path=root / "log.csv")
    run: Path = next((root / "runs").iterdir())
    return TestClient(create_app(ModelPredictor.from_dir(run)))


def predict(client: TestClient, **overrides: object) -> dict:
    response = client.post("/api/predict", json={**BASE, **overrides})
    assert response.status_code == 200, response.text
    body = response.json()
    assert all(math.isfinite(body[key]) for key in ("predicted_hours", "range_low", "range_high"))
    assert 0.25 <= body["range_low"] <= body["predicted_hours"] <= body["range_high"] <= 80
    assert body["effort_tier"] in TIERS
    return body


def test_empty_description_warns(client: TestClient) -> None:
    body = predict(client, description="")
    assert body["confidence_warning"].startswith("No description")


def test_missing_description_warns(client: TestClient) -> None:
    payload = {key: value for key, value in BASE.items() if key != "description"}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["confidence_warning"].startswith("No description")


def test_one_word_title_warns(client: TestClient) -> None:
    body = predict(client, title="Crash", description="")
    assert body["confidence_warning"].startswith("Very little text")


def test_two_word_title_warns(client: TestClient) -> None:
    body = predict(client, title="Fix login", description="")
    assert body["confidence_warning"].startswith("Very little text")


def test_description_at_limit_is_accepted(client: TestClient) -> None:
    predict(client, description="a" * 20000)


def test_description_over_limit_is_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={**BASE, "description": "a" * 20001})
    assert response.status_code == 422


def test_short_title_is_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={**BASE, "title": "ab"})
    assert response.status_code == 422


def test_long_title_is_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={**BASE, "title": "a" * 201})
    assert response.status_code == 422


def test_script_tag_does_not_influence_prediction(client: TestClient) -> None:
    plain = predict(client, title="Fix login", description="")
    injected = predict(client, title="<script>alert(1)</script>Fix login", description="")
    assert injected["predicted_hours"] == plain["predicted_hours"]
    assert injected["range_low"] == plain["range_low"]
    assert injected["range_high"] == plain["range_high"]


def test_emoji_only_description(client: TestClient) -> None:
    predict(client, description="\U0001f525\U0001f680\U0001f41b" * 10)


def test_russian_text_warns_about_unknown_words(client: TestClient) -> None:
    body = predict(
        client,
        title="Исправить ошибку входа в систему",
        description="Пользователь не может войти после обновления страницы",
    )
    assert body["confidence_warning"].startswith("Most words are unknown")


def test_gibberish_warns_about_unknown_words(client: TestClient) -> None:
    body = predict(client, title="qzxv wkjh plmn brtx", description="xkcd qwpo zmnb vlkj hgfd sdfg")
    assert body["confidence_warning"].startswith("Most words are unknown")


@pytest.mark.parametrize("field,value", [("issue_type", "Epic"), ("priority", "Urgent")])
def test_wrong_enum_is_rejected(client: TestClient, field: str, value: str) -> None:
    response = client.post("/api/predict", json={**BASE, field: value})
    assert response.status_code == 422


def test_extra_field_is_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={**BASE, "assignee": "x"})
    assert response.status_code == 422


def test_missing_title_is_rejected(client: TestClient) -> None:
    payload = {key: value for key, value in BASE.items() if key != "title"}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422
