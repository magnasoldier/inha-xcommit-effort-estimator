import hashlib
import os
import re
import secrets
from pathlib import Path

BOT_NAME_PATTERN = re.compile(
    r"(bot$|^bot|bot[-_.\s\d]|^(jenkins|hudson|hadoopqa|buildbot)\b)", re.IGNORECASE
)
SALT_ENV_VAR = "XCOMMIT_AUTHOR_SALT"


def is_bot(name: str | None, display_name: str | None) -> bool:
    return any(value is not None and BOT_NAME_PATTERN.search(value) for value in (name, display_name))


def load_salt(data_dir: Path) -> str:
    from_env = os.environ.get(SALT_ENV_VAR)
    if from_env:
        return from_env
    salt_path = data_dir / "raw" / ".author_salt"
    if salt_path.exists():
        return salt_path.read_text(encoding="utf-8").strip()
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(16)
    salt_path.write_text(salt, encoding="utf-8")
    return salt


def hash_author(salt: str, name: str | None) -> str | None:
    if name is None:
        return None
    return hashlib.sha256((salt + name).encode()).hexdigest()[:12]
