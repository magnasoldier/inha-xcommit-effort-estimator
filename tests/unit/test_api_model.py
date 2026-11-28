import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.artifacts import ArtifactError, load_model_config, verify_manifest
from ml.config import TrainConfig
from ml.train import run_training
from xcommit_core.features import SOURCES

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
