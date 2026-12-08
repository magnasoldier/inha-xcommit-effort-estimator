import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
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
from release_common import (  # noqa: E402
    RELEASE_FILES,
    REPO,
    asset_url,
    find_github_token,
    tarball_name,
)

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


def write_log(path: Path, run: Path, splits: tuple[str, ...] = ("val", "test")) -> Path:
    run_id = json.loads((run / "model_config.json").read_text())["run_id"]
    lines = ["run_id,split,mae_h,mdae_h,coverage80"]
    values = {"val": "6.9607,2.5718,0.8002", "test": "6.6585,2.5626,0.8150"}
    lines += [f"{run_id},{split},{values[split]}" for split in splits]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def publish_run(run: Path, release_dir: Path, capsys: pytest.CaptureFixture) -> str:
    log = write_log(release_dir.parent.parent / "log.csv", run)
    code = publish_artifacts.main(
        [
            "--run",
            str(run),
            "--tag",
            TAG,
            "--release-dir",
            str(release_dir),
            "--log",
            str(log),
            "--dry-run",
        ]
    )
    assert code == 0
    return capsys.readouterr().out


def test_release_excludes_raw_text_files() -> None:
    assert "golden_parity.json" not in RELEASE_FILES


def test_names_and_urls() -> None:
    assert tarball_name("model-v1.0") == "xcommit-model-model-v1.0.tar.gz"
    assert asset_url("model-v1.0").startswith(
        "https://github.com/magnasoldier/inha-xcommit-effort-estimator/releases/download/model-v1.0/"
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
    assert "coverage80 0.800" in output
    assert "val MAE 6.96 h, MdAE 2.57 h" in output
    assert "test MAE 6.66 h" in output
    assert f"run {manifest['run_id']}, model {manifest['model']}" in output
    assert "dry run" in output


def test_publish_refuses_log_without_test_row(
    run_copy: Path, release_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    log = write_log(tmp_path / "partial.csv", run_copy, ("val",))
    code = publish_artifacts.main(
        ["--run", str(run_copy), "--tag", TAG, "--release-dir", str(release_dir), "--log", str(log)]
    )
    assert code == 1
    assert "no test row" in capsys.readouterr().err


def test_release_folder_reports_the_tag_as_model_version(
    run_copy: Path, release_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    publish_run(run_copy, release_dir, capsys)
    assert ModelPredictor.from_dir(release_dir).model_version == TAG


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


SECRET = "ghp_supersecret123"
API_BASE = f"https://api.github.com/repos/{REPO}"


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@pytest.fixture
def clean_token_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)


def fake_gh(monkeypatch: pytest.MonkeyPatch, stdout: str = "", returncode: int = 0) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, returncode, stdout, ""),
    )


def test_token_order_env_first(monkeypatch: pytest.MonkeyPatch, clean_token_env: None) -> None:
    fake_gh(monkeypatch, "from-gh\n")
    assert find_github_token() == "from-gh"
    monkeypatch.setenv("GITHUB_TOKEN", "from-github-token")
    assert find_github_token() == "from-github-token"
    monkeypatch.setenv("GH_TOKEN", "from-gh-token")
    assert find_github_token() == "from-gh-token"


def test_token_none_when_gh_missing_or_failing(
    monkeypatch: pytest.MonkeyPatch, clean_token_env: None
) -> None:
    assert find_github_token() is None
    fake_gh(monkeypatch, "", returncode=1)
    assert find_github_token() is None
    fake_gh(monkeypatch, "  \n", returncode=0)
    assert find_github_token() is None

    def boom(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("gh", 10)

    monkeypatch.setattr(subprocess, "run", boom)
    assert find_github_token() is None


def run_download(tmp_path: Path, extra: list[str] | None = None) -> int:
    release = tmp_path / "release"
    release.mkdir(exist_ok=True)
    (release / "MANIFEST.json").write_text(json.dumps({"tag": TAG, "files": []}), encoding="utf-8")
    return download_artifacts.main(["--tag", TAG, "--release-dir", str(release), *(extra or [])])


def empty_tarball_bytes() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz"):
        pass
    return buffer.getvalue()


def test_token_download_uses_api_with_unredirected_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("GH_TOKEN", SECRET)
    seen: list[urllib.request.Request] = []
    release_json = json.dumps(
        {"assets": [{"name": "other.zip", "id": 1}, {"name": tarball_name(TAG), "id": 42}]}
    ).encode()

    def fake_urlopen(request: urllib.request.Request, timeout: int) -> FakeResponse:
        seen.append(request)
        assert timeout == download_artifacts.NETWORK_TIMEOUT_SECONDS
        if request.full_url.endswith(f"/releases/tags/{TAG}"):
            return FakeResponse(release_json)
        return FakeResponse(empty_tarball_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert run_download(tmp_path) == 0
    lookup, asset = seen
    assert lookup.full_url == f"{API_BASE}/releases/tags/{TAG}"
    assert asset.full_url == f"{API_BASE}/releases/assets/42"
    assert lookup.get_header("Accept") == "application/vnd.github+json"
    assert asset.get_header("Accept") == "application/octet-stream"
    for request in seen:
        assert request.get_header("X-github-api-version") == "2022-11-28"
        assert request.unredirected_hdrs["Authorization"] == f"Bearer {SECRET}"
        assert "Authorization" not in request.headers
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


def test_authorization_not_forwarded_on_redirect() -> None:
    request = download_artifacts.api_request(f"{API_BASE}/releases/assets/42", SECRET, "x")
    handler = urllib.request.HTTPRedirectHandler()
    redirected = handler.redirect_request(request, None, 302, "Found", {}, "https://objects.example.com/blob")
    assert redirected is not None
    assert redirected.full_url == "https://objects.example.com/blob"
    assert not any(key.lower() == "authorization" for key, _ in redirected.header_items())
    assert not any(key.lower() == "authorization" for key in redirected.unredirected_hdrs)


def test_token_download_missing_asset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("GH_TOKEN", SECRET)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda request, timeout: FakeResponse(json.dumps({"assets": []}).encode()),
    )
    assert run_download(tmp_path) == 1
    err = capsys.readouterr().err
    assert TAG in err and tarball_name(TAG) in err
    assert SECRET not in err


def test_token_download_404_error_hides_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("GH_TOKEN", SECRET)

    def deny(request: urllib.request.Request, timeout: int) -> None:
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", deny)
    assert run_download(tmp_path) == 1
    captured = capsys.readouterr()
    assert "404" in captured.err
    assert SECRET not in captured.out + captured.err


def test_anonymous_download_uses_public_url(
    monkeypatch: pytest.MonkeyPatch, clean_token_env: None, tmp_path: Path
) -> None:
    seen: list[object] = []

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        seen.append(request)
        return FakeResponse(empty_tarball_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert run_download(tmp_path) == 0
    assert seen == [asset_url(TAG)]


def test_anonymous_404_suggests_private_repo(
    monkeypatch: pytest.MonkeyPatch,
    clean_token_env: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    def missing(request: object, timeout: int) -> None:
        raise urllib.error.HTTPError(str(request), 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", missing)
    assert run_download(tmp_path) == 1
    err = capsys.readouterr().err
    assert "may be private" in err
    assert "GH_TOKEN" in err and "gh auth login" in err and "--from-file" in err


def test_explicit_url_skips_api_and_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GH_TOKEN", SECRET)
    seen: list[object] = []

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        seen.append(request)
        return FakeResponse(empty_tarball_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert run_download(tmp_path, ["--url", "https://example.com/m.tar.gz"]) == 0
    assert seen == ["https://example.com/m.tar.gz"]
