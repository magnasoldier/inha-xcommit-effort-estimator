import pytest

from xcommit_core.tokenizer import MAX_TOKEN_LEN, preprocess, split_identifier, tokenize


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("camelCaseWord", ["camel", "case", "word"]),
        ("HTTPServerError", ["http", "server", "error"]),
        ("snake_case_name", ["snake", "case", "name"]),
        ("org.apache.hadoop.FileSystem", ["org", "apache", "hadoop", "file", "system"]),
        ("utf8mb4", ["utf8mb4"]),
    ],
)
def test_split_identifier(word: str, expected: list[str]) -> None:
    assert split_identifier(word) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ha_innobase::open()", ["ha", "innobase", "open"]),
        ("[CODE_BLOCK] Fix NPE", ["[CODE_BLOCK]", "fix", "npe"]),
        ("[FOO] x", ["foo", "x"]),
        ("Привет мир", ["привет", "мир"]),
        ("a.b, c!", ["a", "b", "c"]),
        ("", []),
        ("fix 🐛 bug", ["fix", "bug"]),
        ("a" * (MAX_TOKEN_LEN + 1), []),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_preprocess() -> None:
    text = "Fix NPE in {{ReplicationManager.start()}} on 10.6.12"
    expected = ["fix", "npe", "in", "replication", "manager", "start", "on", "[VER]"]
    assert preprocess(text) == expected


def test_preprocess_none() -> None:
    assert preprocess(None) == []
