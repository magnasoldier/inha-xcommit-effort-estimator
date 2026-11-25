import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from xcommit_core.text import SPECIAL_TOKENS

PAD = "<PAD>"
UNK = "<UNK>"
PAD_ID = 0
UNK_ID = 1


class Vocab:
    def __init__(self, tokens: list[str]) -> None:
        if len(tokens) < 2 or tokens[0] != PAD or tokens[1] != UNK:
            raise ValueError(f"vocabulary must start with {PAD} and {UNK}")
        if len(set(tokens)) != len(tokens):
            raise ValueError("vocabulary tokens must be unique")
        self.tokens = list(tokens)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], min_freq: int = 3, max_size: int = 30000) -> "Vocab":
        reserved = {PAD, UNK, *SPECIAL_TOKENS}
        counts: Counter[str] = Counter()
        for tokens in token_lists:
            counts.update(token for token in tokens if token not in reserved)
        frequent = sorted(
            (item for item in counts.items() if item[1] >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        tokens = [PAD, UNK, *SPECIAL_TOKENS]
        for token, _ in frequent:
            if len(tokens) >= max_size:
                break
            tokens.append(token)
        return cls(tokens)

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: object) -> bool:
        return token in self.token_to_id

    def id_of(self, token: str) -> int:
        return self.token_to_id.get(token, UNK_ID)

    def encode(self, tokens: list[str], max_len: int | None = None) -> list[int]:
        if max_len is not None:
            tokens = tokens[:max_len]
        return [self.id_of(token) for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.tokens[index] for index in ids]

    def oov_ratio(self, tokens: list[str]) -> float:
        if not tokens:
            return 1.0
        return sum(1 for token in tokens if token not in self.token_to_id) / len(tokens)

    def save(self, path: Path) -> None:
        payload = json.dumps(self.token_to_id, ensure_ascii=False, separators=(",", ":"))
        Path(path).write_text(payload, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        mapping = json.loads(Path(path).read_text(encoding="utf-8"))
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("vocabulary ids must be contiguous from 0")
        tokens = [token for token, _ in sorted(mapping.items(), key=lambda item: item[1])]
        return cls(tokens)
