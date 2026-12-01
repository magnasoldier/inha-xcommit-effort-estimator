import numpy as np
import torch

from ml.pretrain_w2v import (
    PAD_INDEX,
    SkipGram,
    build_vocabulary,
    deduplicate,
    keep_probabilities,
    nearest_neighbours,
    negative_table,
    sample_negatives,
    train_chunk,
    window_pairs,
)


def test_window_pairs_stay_inside_window_and_document():
    ids = torch.tensor([1, 2, 3, 4, 5, 6])
    doc_ids = torch.tensor([0, 0, 0, 1, 1, 1])
    centers, contexts = window_pairs(ids, doc_ids, window=2, generator=torch.Generator().manual_seed(0))
    pairs = set(zip(centers.tolist(), contexts.tolist(), strict=True))
    assert (1, 2) in pairs and (2, 1) in pairs
    assert all(abs(center - context) <= 2 for center, context in pairs)
    assert all((center <= 3) == (context <= 3) for center, context in pairs)
    assert not any(center == context for center, context in pairs)


def test_window_one_yields_adjacent_pairs_only():
    ids = torch.tensor([1, 2, 3, 4])
    centers, contexts = window_pairs(ids, torch.zeros(4, dtype=torch.long), window=1)
    assert sorted(zip(centers.tolist(), contexts.tolist(), strict=True)) == [
        (1, 2),
        (2, 1),
        (2, 3),
        (3, 2),
        (3, 4),
        (4, 3),
    ]


def test_negatives_never_include_padding():
    frequencies = torch.tensor([0, 50, 30, 10, 5])
    distribution = negative_table(frequencies)
    assert distribution[PAD_INDEX] == 0
    sampled = sample_negatives(distribution, 5000, 5, torch.Generator().manual_seed(1))
    assert sampled.shape == (5000, 5)
    assert not (sampled == PAD_INDEX).any()


def test_negative_table_flattens_frequencies():
    distribution = negative_table(torch.tensor([0, 100, 1]))
    assert float(distribution[1] / distribution[2]) < 100


def test_frequent_words_are_subsampled_more():
    keep = keep_probabilities(torch.tensor([0, 1_000_000, 10]), threshold=1e-5)
    assert keep[1] < 0.1
    assert keep[2] == 1.0


def test_loss_decreases_on_toy_corpus():
    torch.manual_seed(0)
    ids = torch.tensor([1, 2, 3, 4] * 200)
    doc_ids = torch.zeros(len(ids), dtype=torch.long)
    centers, contexts = window_pairs(ids, doc_ids, window=2)
    distribution = negative_table(torch.tensor([0, 200, 200, 200, 200]))
    model = SkipGram(5, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = [train_chunk(model, optimizer, centers, contexts, distribution, 3, 256)[0] for _ in range(6)]
    assert losses[-1] < losses[0]


def test_vocabulary_min_count_and_padding():
    tokens, frequencies = build_vocabulary([["a", "b", "a"], ["a", "c"]], min_count=2)
    assert tokens == ["<PAD>", "a"]
    assert frequencies.tolist() == [0, 3]


def test_deduplicate_keeps_first_occurrence():
    assert deduplicate(["x", "y", "x"]) == ["x", "y"]


def test_nearest_neighbours_skip_missing_words():
    tokens = ["<PAD>", "a", "b", "c"]
    vectors = np.array([[0, 0], [1, 0], [0.9, 0.1], [-1, 0]], dtype=np.float32)
    result = nearest_neighbours(vectors, tokens, words=("a", "missing"), count=2)
    assert result == {"a": ["b", "c"]}
