import json
from pathlib import Path

import pytest

from xcommit_core.text import SPECIAL_TOKENS
from xcommit_core.vocab import PAD_ID, UNK_ID, Vocab

CORPUS = [["a", "b", "a"], ["a", "c"]]


@pytest.fixture
def vocab() -> Vocab:
    return Vocab.build(CORPUS, min_freq=1)


def test_build_layout(vocab: Vocab) -> None:
    assert len(vocab) == 11
    assert vocab.id_of("<PAD>") == PAD_ID == 0
    assert vocab.id_of("<UNK>") == UNK_ID == 1
    for offset, token in enumerate(SPECIAL_TOKENS):
        assert vocab.id_of(token) == 2 + offset
    assert [vocab.id_of(token) for token in "abc"] == [8, 9, 10]


def test_build_min_freq() -> None:
    vocab = Vocab.build(CORPUS, min_freq=2)
    assert vocab.tokens[8:] == ["a"]


def test_build_max_size() -> None:
    vocab = Vocab.build(CORPUS, min_freq=1, max_size=9)
    assert vocab.tokens[8:] == ["a"]
    assert len(vocab) == 9


def test_build_ignores_reserved_tokens_in_corpus() -> None:
    vocab = Vocab.build([["[NUM]", "<PAD>", "x"]], min_freq=1)
    assert len(vocab) == 9
    assert vocab.id_of("x") == 8


def test_build_orders_by_count_then_token() -> None:
    vocab = Vocab.build([["b", "a", "c", "c"]], min_freq=1)
    assert vocab.tokens[8:] == ["c", "a", "b"]


def test_encode_decode(vocab: Vocab) -> None:
    assert vocab.encode(["a", "zzz"]) == [8, 1]
    assert vocab.encode(["a", "b", "c"], max_len=2) == [8, 9]
    assert vocab.decode([8, 1]) == ["a", "<UNK>"]


def test_contains(vocab: Vocab) -> None:
    assert "a" in vocab
    assert "zzz" not in vocab


def test_oov_ratio(vocab: Vocab) -> None:
    assert vocab.oov_ratio(["a", "zzz"]) == 0.5
    assert vocab.oov_ratio([]) == 1.0


def test_save_load_round_trip(vocab: Vocab, tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    vocab.save(path)
    loaded = Vocab.load(path)
    assert loaded.token_to_id == vocab.token_to_id


def test_save_is_compact_and_sorted_by_id(vocab: Vocab, tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    vocab.save(path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith('{"<PAD>":0,"<UNK>":1,')
    assert list(json.loads(text).values()) == list(range(len(vocab)))


def test_load_rejects_wrong_special_ids(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"<UNK>": 0, "<PAD>": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        Vocab.load(path)


def test_load_rejects_gaps(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"<PAD>": 0, "<UNK>": 1, "x": 3}), encoding="utf-8")
    with pytest.raises(ValueError):
        Vocab.load(path)


def test_init_rejects_missing_specials() -> None:
    with pytest.raises(ValueError):
        Vocab(["x", "y"])
