import hashlib
from pathlib import Path

RELEASE_FILES = (
    "model.pt",
    "model_config.json",
    "vocab.json",
    "metadata_scaler.json",
    "golden_parity.json",
    "train_log.csv",
)
MANIFEST_NAME = "MANIFEST.json"
REPO = "magnasoldier/xcommit-effort-estimator"
HASH_CHUNK_BYTES = 1 << 20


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
