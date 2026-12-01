import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ml.config import TrainConfig
from ml.nn_predictor import load_run
from ml.train import SOURCE_MASK_PROBABILITY, mask_sources, run_training
from xcommit_core.features import SOURCES

WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]
RUN_FILES = {
    "model.pt",
    "vocab.json",
    "metadata_scaler.json",
    "model_config.json",
    "golden_parity.json",
    "train_log.csv",
}


def make_frame(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        words = rng.choice(WORDS, size=6)
        hours = float(np.exp(rng.uniform(np.log(0.5), np.log(30))))
        rows.append(
            {
                "issue_id": f"X-{seed}-{index:04d}",
                "source": SOURCES[index % 3],
                "project": "P",
                "title": " ".join(words[:3]),
                "description": " ".join(words) + " see https://example.org/a",
                "issue_type": ["Bug", "Task"][index % 2],
                "priority": ["High", "Low", "Medium"][index % 3],
                "hours": hours,
                "tier": "S",
                "created": "2020-01-01",
                "cluster_id": index,
                "n_worklogs": 1,
                "n_loggers": 1,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    processed = tmp_path / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_frame(80, 1).to_parquet(processed / "train.parquet")
    make_frame(40, 2).to_parquet(processed / "val.parquet")
    return tmp_path / "data"


@pytest.fixture
def config() -> TrainConfig:
    return TrainConfig(
        name="tiny", embed_dim=8, hidden_dim=16, batch_size=16, max_epochs=2, min_freq=1, seed=7
    )


def train(config: TrainConfig, data_dir: Path, tmp_path: Path, tag: str) -> Path:
    return run_training(
        config,
        data_dir=data_dir,
        runs_dir=tmp_path / f"runs_{tag}",
        log_path=tmp_path / f"log_{tag}.csv",
    )


def test_run_folder_and_golden_parity(data_dir, config, tmp_path):
    run_dir = train(config, data_dir, tmp_path, "a")
    assert {path.name for path in run_dir.iterdir()} == RUN_FILES
    golden = json.loads((run_dir / "golden_parity.json").read_text())
    assert len(golden) == 40
    predictor = load_run(run_dir)
    frame = pd.DataFrame([entry["inputs"] for entry in golden])
    predictions = predictor.predict(frame)
    expected = np.array([entry["expected"]["hours"] for entry in golden])
    assert np.allclose(predictions.hours, expected, atol=1e-6)
    title_ids, desc_ids, metadata = predictor.encode(frame)
    assert title_ids[0] == golden[0]["expected"]["title_ids"]
    assert desc_ids[0] == golden[0]["expected"]["desc_ids"]
    assert np.allclose(metadata[0], golden[0]["expected"]["metadata"])


def test_log_has_one_validation_row(data_dir, config, tmp_path):
    train(config, data_dir, tmp_path, "a")
    with (tmp_path / "log_a.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["split"] == "val"
    assert rows[0]["exp_id"] == "4"


def test_same_seed_gives_identical_predictions(data_dir, config, tmp_path):
    first = load_run(train(config, data_dir, tmp_path, "a"))
    second = load_run(train(config, data_dir, tmp_path, "b"))
    val = pd.read_parquet(data_dir / "processed" / "v2" / "val.parquet")
    assert np.array_equal(first.predict_hours(val), second.predict_hours(val))


def test_load_run_refuses_wrong_preprocess_version(data_dir, config, tmp_path):
    run_dir = train(config, data_dir, tmp_path, "a")
    path = run_dir / "model_config.json"
    payload = json.loads(path.read_text())
    payload["preprocess_version"] = "stale"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_run(run_dir)


def test_huber_log_run_uses_log_target(data_dir, config, tmp_path):
    run_dir = train(replace(config, loss="huber_log"), data_dir, tmp_path, "a")
    payload = json.loads((run_dir / "model_config.json").read_text())
    assert payload["target"] == "log1p_hours"
    assert payload["loss"] == "huber_log"


def test_source_masking_only_touches_source_columns():
    meta = torch.zeros(2000, 10)
    meta[:, -4:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    generator = torch.Generator().manual_seed(0)
    masked = mask_sources(meta, generator, SOURCE_MASK_PROBABILITY)
    assert torch.equal(masked[:, :-4], meta[:, :-4])
    changed = (masked[:, -1] == 1.0).float().mean().item()
    assert 0.25 < changed < 0.35
    assert torch.all(masked[:, -4:].sum(dim=1) == 1.0)
    assert torch.equal(meta[:, -4:][0], torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_validation_inputs_ignore_source(data_dir, config, tmp_path):
    predictor = load_run(train(config, data_dir, tmp_path, "a"))
    val = pd.read_parquet(data_dir / "processed" / "v2" / "val.parquet")
    other = val.assign(source="mariadb")
    assert np.array_equal(predictor.encode(val)[2], predictor.encode(other)[2])


def test_nn_v2_cnn_run_reproduces_golden_parity(data_dir, config, tmp_path):
    cnn_config = replace(
        config,
        model="nn_v2_cnn",
        loss="huber_log",
        filters=4,
        max_epochs=1,
        exp_id="5",
        what_changed="cnn",
    )
    run_dir = train(cnn_config, data_dir, tmp_path, "cnn")
    golden = json.loads((run_dir / "golden_parity.json").read_text())
    predictor = load_run(run_dir)
    frame = pd.DataFrame([entry["inputs"] for entry in golden])
    expected = np.array([entry["expected"]["hours"] for entry in golden])
    assert np.allclose(predictor.predict(frame).hours, expected, atol=1e-6)
    with (tmp_path / "log_cnn.csv").open() as handle:
        assert list(csv.DictReader(handle))[0]["exp_id"] == "5"


def test_nn_v2_bilstm_run_reproduces_golden_parity(data_dir, config, tmp_path):
    bilstm_config = replace(
        config,
        model="nn_v2_bilstm",
        loss="huber_log",
        lstm_hidden=6,
        attention_dim=5,
        max_epochs=1,
        exp_id="6",
        what_changed="bilstm",
    )
    run_dir = train(bilstm_config, data_dir, tmp_path, "bilstm")
    golden = json.loads((run_dir / "golden_parity.json").read_text())
    predictor = load_run(run_dir)
    frame = pd.DataFrame([entry["inputs"] for entry in golden])
    expected = np.array([entry["expected"]["hours"] for entry in golden])
    assert np.allclose(predictor.predict(frame).hours, expected, atol=1e-6)
    with (tmp_path / "log_bilstm.csv").open() as handle:
        assert list(csv.DictReader(handle))[0]["exp_id"] == "6"


def test_model_config_records_device(data_dir, config, tmp_path):
    run_dir = train(config, data_dir, tmp_path, "a")
    payload = json.loads((run_dir / "model_config.json").read_text())
    assert payload["device"] == "cpu"
