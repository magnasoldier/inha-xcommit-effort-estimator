import hashlib
import os
import shutil
import subprocess
from pathlib import Path

RELEASE_FILES = (
    "model.pt",
    "model_config.json",
    "vocab.json",
    "metadata_scaler.json",
    "train_log.csv",
)
MANIFEST_NAME = "MANIFEST.json"
REPO = "magnasoldier/inha-xcommit-effort-estimator"
HASH_CHUNK_BYTES = 1 << 20
TOKEN_ENV_NAMES = ("GH_TOKEN", "GITHUB_TOKEN")
GH_TOKEN_TIMEOUT_SECONDS = 10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tarball_name(tag: str) -> str:
    return f"xcommit-model-{tag}.tar.gz"


def asset_url(tag: str) -> str:
    return f"https://github.com/{REPO}/releases/download/{tag}/{tarball_name(tag)}"


def find_github_token() -> str | None:
    for name in TOKEN_ENV_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    gh = shutil.which("gh")
    if gh is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603
            [gh, "auth", "token"],
            capture_output=True,
            text=True,
            timeout=GH_TOKEN_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None
