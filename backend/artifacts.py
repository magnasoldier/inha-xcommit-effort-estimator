import hashlib
import json
from pathlib import Path

from xcommit_core.version import PREPROCESS_VERSION

REQUIRED_FILES = ("model_config.json", "vocab.json", "metadata_scaler.json", "model.pt")
MANIFEST_NAME = "MANIFEST.json"
HASH_CHUNK_BYTES = 1 << 20


class ArtifactError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(artifact_dir: Path) -> str | None:
    artifact_dir = Path(artifact_dir)
    manifest_path = artifact_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("files", []):
        path = artifact_dir / entry["name"]
        if not path.is_file():
            raise ArtifactError(f"file listed in {MANIFEST_NAME} is missing: {entry['name']}")
        if file_sha256(path) != entry["sha256"]:
            raise ArtifactError(f"checksum mismatch for {entry['name']}")
    return manifest.get("tag")


def load_model_config(artifact_dir: Path) -> dict:
    artifact_dir = Path(artifact_dir)
    if any(not (artifact_dir / name).is_file() for name in REQUIRED_FILES):
        raise ArtifactError(
            f"no model artifacts in {artifact_dir}: run `make download-model` "
            "or pass ARTIFACT_DIR=<run folder>"
        )
    config = json.loads((artifact_dir / "model_config.json").read_text(encoding="utf-8"))
    if config.get("preprocess_version") != PREPROCESS_VERSION:
        raise ArtifactError(
            f"preprocess_version mismatch: artifacts have {config.get('preprocess_version')}, "
            f"code has {PREPROCESS_VERSION}"
        )
    return config
