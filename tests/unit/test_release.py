import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.config import TrainConfig
from ml.train import run_training
from xcommit_core.features import SOURCES

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_artifacts  # noqa: E402
import publish_artifacts  # noqa: E402
from release_common import RELEASE_FILES, asset_url, tarball_name  # noqa: E402

from backend.artifacts import verify_manifest  # noqa: E402
from backend.predictor import ModelPredictor  # noqa: E402

WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]
TAG = "model-test"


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
    run_training(config, data_dir=root / "data", runs_dir=root / "runs", log_path=root / "log.csv")
    return next((root / "runs").iterdir())


@pytest.fixture
def run_copy(trained_run: Path, tmp_path: Path) -> Path:
    target = tmp_path / "run"
    shutil.copytree(trained_run, target)
    return target


@pytest.fixture
def release_dir(tmp_path: Path) -> Path:
    return tmp_path / "artifacts" / "release"


def publish_run(run: Path, release_dir: Path, capsys: pytest.CaptureFixture) -> str:
    code = publish_artifacts.main(
        ["--run", str(run), "--tag", TAG, "--release-dir", str(release_dir), "--dry-run"]
    )
    assert code == 0
    return capsys.readouterr().out


def test_release_excludes_raw_text_files() -> None:
    assert "golden_parity.json" not in RELEASE_FILES


def test_names_and_urls() -> None:
    assert tarball_name("model-v1.0") == "xcommit-model-model-v1.0.tar.gz"
    assert asset_url("model-v1.0").startswith(
        "https://github.com/magnasoldier/xcommit-effort-estimator/releases/download/model-v1.0/"
    )


def test_publish_dry_run_writes_manifest_and_tarball(
    run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    output = publish_run(run_copy, release_dir, capsys)
    manifest_text = (release_dir / "MANIFEST.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert manifest_text.endswith("}\n")
    assert manifest["tag"] == TAG
    assert manifest["run_id"] == json.loads((run_copy / "model_config.json").read_text())["run_id"]
    names = [entry["name"] for entry in manifest["files"]]
    assert names == sorted(RELEASE_FILES)
    for entry in manifest["files"]:
        content = (run_copy / entry["name"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert entry["bytes"] == len(content)
    tarball = release_dir.parent / tarball_name(TAG)
    with tarfile.open(tarball) as archive:
        assert sorted(archive.getnames()) == sorted([*RELEASE_FILES, "MANIFEST.json"])
    assert f"gh release create {TAG} " in output
    assert "--title 'xCommit model model-test'" in output
    assert "coverage80" in output
    assert "dry run" in output


def test_publish_clears_stale_files(run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture) -> None:
    release_dir.mkdir(parents=True)
    (release_dir / "stale.bin").write_text("x")
    publish_run(run_copy, release_dir, capsys)
    assert not (release_dir / "stale.bin").exists()


def test_publish_refuses_missing_file(
    run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    (run_copy / "vocab.json").unlink()
    code = publish_artifacts.main(["--run", str(run_copy), "--tag", TAG, "--release-dir", str(release_dir)])
    assert code == 1
    assert "vocab.json" in capsys.readouterr().err
    assert not release_dir.exists()


def test_publish_refuses_wrong_preprocess_version(
    run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    path = run_copy / "model_config.json"
    config = json.loads(path.read_text())
    config["preprocess_version"] = "stale"
    path.write_text(json.dumps(config))
    code = publish_artifacts.main(["--run", str(run_copy), "--tag", TAG, "--release-dir", str(release_dir)])
    assert code == 1
    assert "preprocess_version" in capsys.readouterr().err


@pytest.fixture
def published(run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture) -> Path:
    publish_run(run_copy, release_dir, capsys)
    return release_dir.parent / tarball_name(TAG)


def download(tarball: Path, release_dir: Path, tag: str = TAG) -> int:
    return download_artifacts.main(
        ["--tag", tag, "--release-dir", str(release_dir), "--from-file", str(tarball)]
    )


def remove_model_files(release_dir: Path) -> None:
    for name in RELEASE_FILES:
        (release_dir / name).unlink()


def test_download_restores_verified_files(
    published: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    remove_model_files(release_dir)
    assert download(published, release_dir) == 0
    assert f"model {TAG} ready in {release_dir}" in capsys.readouterr().out
    assert verify_manifest(release_dir) == TAG
    assert ModelPredictor.from_dir(release_dir) is not None


def test_download_rejects_tampered_tarball(
    published: Path, release_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    remove_model_files(release_dir)
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(published) as source, tarfile.open(tampered, "w:gz") as target:
        for member in source.getmembers():
            payload = source.extractfile(member).read()
            if member.name == "vocab.json":
                payload = payload + b" "
                member.size = len(payload)
            target.addfile(member, io.BytesIO(payload))
    assert download(tampered, release_dir) == 1
    assert "vocab.json" in capsys.readouterr().err
    assert [name for name in RELEASE_FILES if (release_dir / name).exists()] == []


def test_download_rejects_manifest_tag_mismatch(
    published: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    assert download(published, release_dir, tag="model-other") == 1
    assert f"committed MANIFEST is for {TAG}, not model-other" in capsys.readouterr().err


def test_download_requires_committed_manifest(
    published: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert download(published, tmp_path / "empty") == 1
    assert "MANIFEST" in capsys.readouterr().err


def test_download_rejects_path_traversal(
    published: Path, release_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    remove_model_files(release_dir)
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(published) as source, tarfile.open(evil, "w:gz") as target:
        for member in source.getmembers():
            target.addfile(member, source.extractfile(member))
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        target.addfile(info, io.BytesIO(b"x"))
    assert download(evil, release_dir) == 1
    assert "unsafe path" in capsys.readouterr().err
    assert not (release_dir.parent / "escape.txt").exists()
    assert [name for name in RELEASE_FILES if (release_dir / name).exists()] == []
