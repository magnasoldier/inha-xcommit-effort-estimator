import hashlib
from pathlib import Path

PREPROCESS_MODULES = ("text.py", "tokenizer.py", "vocab.py", "features.py", "scaler.py", "tiers.py")


def compute_preprocess_version() -> str:
    digest = hashlib.sha256()
    directory = Path(__file__).parent
    for module in PREPROCESS_MODULES:
        digest.update(module.encode() + b"\0" + (directory / module).read_bytes())
    return digest.hexdigest()[:12]


PREPROCESS_VERSION: str = compute_preprocess_version()
