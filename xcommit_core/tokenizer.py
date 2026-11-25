import re

from xcommit_core.text import SPECIAL_TOKENS, normalize_text

MAX_TOKEN_LEN = 30

IDENTIFIER_SEPARATORS = re.compile(r"[_.$-]+")
LOWER_TO_UPPER = re.compile(r"([a-z0-9])([A-Z])")
ACRONYM_TO_WORD = re.compile(r"([A-Z]+)([A-Z][a-z])")
SCANNER = re.compile(
    "(?P<special>" + "|".join(re.escape(token) for token in SPECIAL_TOKENS) + ")"
    r"|(?P<word>[^\W_](?:[\w.$-]*[^\W_])?)"
)


def split_identifier(word: str) -> list[str]:
    tokens: list[str] = []
    for part in IDENTIFIER_SEPARATORS.split(word):
        part = LOWER_TO_UPPER.sub(r"\1 \2", part)
        part = ACRONYM_TO_WORD.sub(r"\1 \2", part)
        tokens.extend(piece.lower() for piece in part.split() if piece)
    return tokens


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in SCANNER.finditer(text):
        if match.group("special") is not None:
            tokens.append(match.group("special"))
        else:
            tokens.extend(split_identifier(match.group("word")))
    return [token for token in tokens if len(token) <= MAX_TOKEN_LEN]


def preprocess(text: str | None) -> list[str]:
    return tokenize(normalize_text(text))
