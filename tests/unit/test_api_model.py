import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.artifacts import ArtifactError, load_model_config, verify_manifest
from backend.predictor import ModelPredictor
from backend.schemas import PredictRequest
from ml.config import TrainConfig
from ml.nn_predictor import load_run
from ml.train import run_training
from xcommit_core.features import SOURCES
from xcommit_core.tiers import tier_from_hours

WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]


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
def trained_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("trained")
    processed = root / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_frame(80, 1).to_parquet(processed / "train.parquet")
    make_frame(40, 2).to_parquet(processed / "val.parquet")
    config = TrainConfig(
        name="tiny", embed_dim=8, hidden_dim=16, batch_size=16, max_epochs=1, min_freq=1, seed=7
    )
    return run_training(config, data_dir=root / "data", runs_dir=root / "runs", log_path=root / "log.csv")


@pytest.fixture
def run_copy(trained_run: Path, tmp_path: Path) -> Path:
    target = tmp_path / "run"
    shutil.copytree(trained_run, target)
    return target


def write_manifest(directory: Path, tag: str, sha_overrides: dict[str, str] | None = None) -> None:
    files = []
    for name in ("model.pt", "vocab.json"):
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        files.append({"name": name, "sha256": (sha_overrides or {}).get(name, digest)})
    (directory / "MANIFEST.json").write_text(json.dumps({"tag": tag, "files": files}))


def test_plain_run_folder_has_no_tag(run_copy: Path) -> None:
    assert verify_manifest(run_copy) is None
    assert load_model_config(run_copy)["run_id"]


def test_correct_manifest_returns_tag(run_copy: Path) -> None:
    write_manifest(run_copy, "model-v9.9")
    assert verify_manifest(run_copy) == "model-v9.9"


def test_wrong_checksum_names_the_file(run_copy: Path) -> None:
    write_manifest(run_copy, "model-v9.9", {"model.pt": "0" * 64})
    with pytest.raises(ArtifactError, match="model.pt"):
        verify_manifest(run_copy)


def test_manifest_listing_missing_file(run_copy: Path) -> None:
    write_manifest(run_copy, "model-v9.9")
    (run_copy / "vocab.json").unlink()
    with pytest.raises(ArtifactError, match="vocab.json"):
        verify_manifest(run_copy)


def test_missing_model_file(run_copy: Path) -> None:
    (run_copy / "model.pt").unlink()
    with pytest.raises(ArtifactError, match="no model artifacts"):
        load_model_config(run_copy)


def test_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="make download-model"):
        load_model_config(tmp_path)


def test_wrong_preprocess_version(run_copy: Path) -> None:
    path = run_copy / "model_config.json"
    payload = json.loads(path.read_text())
    payload["preprocess_version"] = "stale"
    path.write_text(json.dumps(payload))
    with pytest.raises(ArtifactError, match="stale"):
        load_model_config(run_copy)


PAYLOAD = {
    "title": "Fix login crash in database query",
    "description": "The query hits a timeout and the cache is cold.",
    "issue_type": "Bug",
    "priority": "High",
}


@pytest.fixture
def client(run_copy: Path) -> TestClient:
    return TestClient(create_app(ModelPredictor.from_dir(run_copy)))


def test_predict_matches_shared_inference_path(client: TestClient, run_copy: Path) -> None:
    response = client.post("/api/predict", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.25 <= body["range_low"] <= body["predicted_hours"] <= body["range_high"] <= 80
    assert body["effort_tier"] == tier_from_hours(body["predicted_hours"])
    expected = load_run(run_copy).predict(pd.DataFrame([PAYLOAD])).hours[0]
    assert body["predicted_hours"] == round(float(expected), 2)
    assert body["interval_level"] == 0.8
    run_id = json.loads((run_copy / "model_config.json").read_text())["run_id"]
    assert body["model_version"] == run_id


def test_golden_inputs_reproduce_expected_hours(trained_run: Path) -> None:
    predictor = ModelPredictor.from_dir(trained_run)
    golden = json.loads((trained_run / "golden_parity.json").read_text())
    for entry in golden[:5]:
        inputs = entry["inputs"]
        request = PredictRequest(
            title=inputs["title"],
            description=inputs["description"],
            issue_type=inputs["issue_type"],
            priority=inputs["priority"],
        )
        assert predictor.predict(request).predicted_hours == round(entry["expected"]["hours"], 2)


def test_manifest_tag_becomes_model_version(run_copy: Path) -> None:
    write_manifest(run_copy, "model-v9.9")
    assert ModelPredictor.from_dir(run_copy).model_version == "model-v9.9"


def test_unknown_words_raise_warning(client: TestClient) -> None:
    payload = {**PAYLOAD, "title": "zzqx yyvw", "description": "qqrt wwxz vvbn mmkl ppdf"}
    body = client.post("/api/predict", json=payload).json()
    assert "unknown" in body["confidence_warning"]
    assert body["oov_ratio"] > 0.7


def test_signals_come_from_shared_features(client: TestClient) -> None:
    description = "see https://example.org and ```code``` here"
    body = client.post("/api/predict", json={**PAYLOAD, "description": description}).json()
    assert body["extracted_signals"]["num_links"] == 1
    assert body["extracted_signals"]["has_code_block"] is True


def test_wrong_enum_is_422(client: TestClient) -> None:
    assert client.post("/api/predict", json={**PAYLOAD, "issue_type": "Epic"}).status_code == 422
