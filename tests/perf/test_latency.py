import os
import statistics
import time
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
WARMUP_REQUESTS = 20
MEASURED_REQUESTS = 200
P95_LIMIT_MS = 50.0
REAL_RUN_ENV = "XCOMMIT_PARITY_RUN"
PAYLOAD = {
    "title": "Fix login crash in database query",
    "description": " ".join(WORDS[index % len(WORDS)] for index in range(150)),
    "issue_type": "Bug",
    "priority": "High",
}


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
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("perf")
    processed = root / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_frame(80, 1).to_parquet(processed / "train.parquet")
    make_frame(40, 2).to_parquet(processed / "val.parquet")
    config = TrainConfig(
        name="perf",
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
    return next((root / "runs").iterdir())


def measure_latencies_ms(run: Path) -> list[float]:
    client = TestClient(create_app(ModelPredictor.from_dir(run)))
    for _ in range(WARMUP_REQUESTS):
        assert client.post("/api/predict", json=PAYLOAD).status_code == 200
    latencies = []
    for _ in range(MEASURED_REQUESTS):
        start = time.perf_counter()
        response = client.post("/api/predict", json=PAYLOAD)
        latencies.append((time.perf_counter() - start) * 1000)
        assert response.status_code == 200
    return latencies


def summarize(latencies: list[float]) -> tuple[float, float]:
    cuts = statistics.quantiles(latencies, n=100, method="inclusive")
    return statistics.median(latencies), cuts[94]


def test_p95_latency_is_below_limit(tiny_run: Path) -> None:
    p50, p95 = summarize(measure_latencies_ms(tiny_run))
    print(f"latency p50={p50:.2f} ms p95={p95:.2f} ms over {MEASURED_REQUESTS} requests")
    assert p95 < P95_LIMIT_MS


def test_real_run_latency_is_reported() -> None:
    location = os.environ.get(REAL_RUN_ENV)
    if not location:
        pytest.skip(f"{REAL_RUN_ENV} is not set")
    p50, p95 = summarize(measure_latencies_ms(Path(location)))
    print(f"real run latency p50={p50:.2f} ms p95={p95:.2f} ms over {MEASURED_REQUESTS} requests")
