import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import FRONTEND_DIST, create_app, create_demo_app, create_demo_app_or_exit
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
    run_training(
        config,
        data_dir=root / "data",
        runs_dir=root / "runs",
        log_path=root / "log.csv",
    )
    return next((root / "runs").iterdir())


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


def test_corrupt_file_message_names_file_and_fix(run_copy: Path) -> None:
    write_manifest(run_copy, "model-v9.9")
    (run_copy / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match=r"model\.pt.*make download-model"):
        verify_manifest(run_copy)


def test_unreadable_weights_message_names_file_and_fix(run_copy: Path) -> None:
    (run_copy / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match=r"model\.pt.*make download-model"):
        ModelPredictor.from_dir(run_copy)


def test_unreadable_config_message_names_file_and_fix(run_copy: Path) -> None:
    (run_copy / "model_config.json").write_text("{broken")
    with pytest.raises(ArtifactError, match=r"model_config\.json.*make download-model"):
        ModelPredictor.from_dir(run_copy)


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


EXPERIMENT_CSV = (
    "exp_id,run_id,model,data_version,split,seed,mae_h,mdae_h,spearman,tier_f1,coverage80,selected\n"
    "1,median-v2-val,median,v2,val,0,7.27,3.0,,0.06,,False\n"
    "2,nn-v2-val,nn_v1,v2,val,13,7.6,4.07,0.31,0.25,0.8,True\n"
)


@pytest.fixture
def experiments_csv(tmp_path: Path) -> Path:
    path = tmp_path / "experiment_log.csv"
    path.write_text(EXPERIMENT_CSV)
    return path


def test_model_info_for_real_predictor(run_copy: Path, experiments_csv: Path) -> None:
    config = json.loads((run_copy / "model_config.json").read_text())
    app = create_app(ModelPredictor.from_dir(run_copy), experiments_path=experiments_csv)
    body = TestClient(app).get("/api/model-info").json()
    assert body["run_id"] == config["run_id"]
    assert body["model"] == config["model"]
    assert body["preprocess_version"] == config["preprocess_version"]
    assert body["params"] == config["params"]
    assert body["interval_level"] == config["conformal"]["level"]
    assert body["val_metrics"]["mae_h"] == config["val_metrics"]["mae_h"]
    assert [row["exp_id"] for row in body["experiments"]] == ["1", "2"]
    assert body["experiments"][0]["spearman"] is None
    assert body["experiments"][1]["selected"] is True


def test_model_info_for_stub(experiments_csv: Path) -> None:
    body = TestClient(create_app(experiments_path=experiments_csv)).get("/api/model-info").json()
    assert body["model"] == "stub"
    assert body["model_version"] == "stub-0"
    assert body["run_id"] is None
    assert body["interval_level"] == 0.8
    assert set(body["val_metrics"].values()) == {None}
    assert len(body["experiments"]) == 2


def test_demo_app_refuses_empty_artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XCOMMIT_ARTIFACT_DIR", str(tmp_path))
    with pytest.raises(ArtifactError, match="no model artifacts"):
        create_demo_app()


def test_demo_app_serves_api_and_ui(run_copy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XCOMMIT_ARTIFACT_DIR", str(run_copy))
    demo_client = TestClient(create_demo_app())
    assert demo_client.get("/api/health").json()["model_loaded"] is True
    assert demo_client.post("/api/predict", json=PAYLOAD).status_code == 200
    if (FRONTEND_DIST / "index.html").exists():
        assert "<html" in demo_client.get("/").text.lower()


def test_wrong_enum_is_422(client: TestClient) -> None:
    assert client.post("/api/predict", json={**PAYLOAD, "issue_type": "Epic"}).status_code == 422


def test_demo_launcher_exits_with_one_line_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XCOMMIT_ARTIFACT_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as raised:
        create_demo_app_or_exit()
    assert str(raised.value).startswith("error: no model artifacts")
    assert "make download-model" in str(raised.value)
