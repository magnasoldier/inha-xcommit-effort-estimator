import re
from pathlib import Path

from xcommit_core.version import PREPROCESS_VERSION, compute_preprocess_version


def test_version_format():
    assert re.fullmatch(r"[0-9a-f]{12}", PREPROCESS_VERSION)


def test_version_stable():
    assert compute_preprocess_version() == compute_preprocess_version() == PREPROCESS_VERSION


def test_version_changes_with_content(monkeypatch):
    original = Path.read_bytes

    def patched(self):
        if self.name == "tiers.py":
            return b"changed"
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", patched)
    assert compute_preprocess_version() != PREPROCESS_VERSION
