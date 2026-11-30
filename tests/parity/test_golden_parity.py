import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.predictor import ModelPredictor
from ml.config import TrainConfig
from ml.nn_predictor import load_run
from ml.train import run_training
from xcommit_core.features import SOURCES

MODEL_NAMES = ("nn_v1", "nn_v2_cnn")
WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]
REAL_RUN_ENV = "XCOMMIT_PARITY_RUN"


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


@pytest.fixture(scope="module", params=MODEL_NAMES)
def tiny_run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp(f"parity_{request.param}")
    processed = root / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_frame(80, 1).to_parquet(processed / "train.parquet")
    make_frame(40, 2).to_parquet(processed / "val.parquet")
    config = TrainConfig(
        name=f"parity-{request.param}",
        model=request.param,
        embed_dim=8,
        hidden_dim=16,
        filters=8,
        batch_size=16,
        max_epochs=1,
        min_freq=1,
        seed=7,
    )
    run_training(config, data_dir=root / "data", runs_dir=root / "runs", log_path=root / "log.csv")
    return next((root / "runs").iterdir())


def check_run(run: Path) -> int:
    golden = json.loads((run / "golden_parity.json").read_text(encoding="utf-8"))
    client = TestClient(create_app(ModelPredictor.from_dir(run)))
    predictor = load_run(run)
    frame = pd.DataFrame([entry["inputs"] for entry in golden])
    title_ids, desc_ids, metadata = predictor.encode(frame)
    for index, entry in enumerate(golden):
        expected = entry["expected"]
        assert title_ids[index] == expected["title_ids"], f"title_ids differ in row {index}"
        assert desc_ids[index] == expected["desc_ids"], f"desc_ids differ in row {index}"
        assert np.allclose(metadata[index], expected["metadata"], atol=1e-6), (
            f"metadata differs in row {index}"
        )
        inputs = entry["inputs"]
        payload = {key: inputs[key] for key in ("title", "description", "issue_type", "priority")}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["predicted_hours"] == round(expected["hours"], 2), f"hours differ in row {index}"
        assert body["range_low"] == round(expected["low"], 2), f"low differs in row {index}"
        assert body["range_high"] == round(expected["high"], 2), f"high differs in row {index}"
    return len(golden)


def test_tiny_run_golden_parity_through_api(tiny_run: Path) -> None:
    assert check_run(tiny_run) > 0


def test_real_run_golden_parity_through_api() -> None:
    location = os.environ.get(REAL_RUN_ENV)
    if not location:
        pytest.skip(f"{REAL_RUN_ENV} is not set")
    assert check_run(Path(location)) > 0
