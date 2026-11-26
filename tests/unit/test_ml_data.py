import numpy as np
import pytest
import torch

from ml.data import (
    DESC_HEAD,
    DESC_TAIL,
    TITLE_MAX,
    EffortDataset,
    collate,
    encode_description,
    encode_texts,
    encode_title,
    truncate_head_tail,
)
from xcommit_core.tokenizer import preprocess
from xcommit_core.vocab import Vocab

WORDS = [f"w{i}" for i in range(400)]


@pytest.fixture
def vocab() -> Vocab:
    return Vocab.build([WORDS], min_freq=1)


def test_truncate_long_keeps_head_and_tail():
    assert truncate_head_tail(list(range(10)), 3, 2) == [0, 1, 2, 8, 9]


def test_truncate_short_unchanged():
    assert truncate_head_tail(list(range(5)), 3, 2) == [0, 1, 2, 3, 4]


def test_truncate_zero_tail():
    assert truncate_head_tail(list(range(10)), 4, 0) == [0, 1, 2, 3]


def test_encode_title_caps_length(vocab):
    assert len(encode_title(vocab, " ".join(WORDS[:40]))) == TITLE_MAX


def test_encode_description_head_and_tail(vocab):
    text = " ".join(WORDS)
    full = vocab.encode(preprocess(text))
    ids = encode_description(vocab, text)
    assert len(ids) == DESC_HEAD + DESC_TAIL
    assert ids[:DESC_HEAD] == full[:DESC_HEAD]
    assert ids[DESC_HEAD:] == full[-DESC_TAIL:]


def test_encode_texts(vocab):
    titles, descs = encode_texts(vocab, ["w1 w2", ""], ["w3", "w4 w5 w6"])
    assert [len(t) for t in titles] == [2, 0]
    assert [len(d) for d in descs] == [1, 3]


def make_dataset(with_targets: bool = True) -> EffortDataset:
    titles = [[2, 3], [2, 3, 4, 5, 6], []]
    descs = [[2], [], [3, 4]]
    meta = np.arange(12, dtype=np.float32).reshape(3, 4)
    targets = np.array([1.0, 2.0, 3.0]) if with_targets else None
    return EffortDataset(titles, descs, meta, targets)


def test_dataset_length_mismatch():
    with pytest.raises(ValueError):
        EffortDataset([[1]], [[1], [2]], np.zeros((1, 2)))


def test_dataset_meta_must_be_2d():
    with pytest.raises(ValueError):
        EffortDataset([[1]], [[1]], np.zeros(3))


def test_item_keys_without_targets():
    item = make_dataset(with_targets=False)[0]
    assert set(item) == {"title", "desc", "meta"}


def test_item_with_target():
    item = make_dataset()[1]
    assert item["target"].dtype == torch.float32 and item["target"].ndim == 0
    assert item["meta"].dtype == torch.float32


def test_collate_shapes_and_masks():
    dataset = make_dataset()
    batch = collate([dataset[i] for i in range(3)])
    assert batch["title"].shape == (3, 5)
    assert batch["title_mask"].sum(dim=1).tolist() == [2, 5, 0]
    assert batch["desc"].shape == (3, 2)
    assert batch["meta"].shape == (3, 4)
    assert batch["target"].shape == (3,)
    assert batch["title"][2].tolist() == [0] * 5


def test_collate_all_empty_has_length_one():
    dataset = EffortDataset([[], []], [[], []], np.zeros((2, 1)))
    batch = collate([dataset[0], dataset[1]])
    assert batch["title"].shape == (2, 1)
    assert "target" not in batch
