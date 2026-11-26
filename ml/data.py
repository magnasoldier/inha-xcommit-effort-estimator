from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from xcommit_core.tokenizer import preprocess
from xcommit_core.vocab import PAD_ID, Vocab

TITLE_MAX = 32
DESC_HEAD = 256
DESC_TAIL = 64


def truncate_head_tail(ids: list[int], head: int, tail: int) -> list[int]:
    if len(ids) <= head + tail:
        return ids
    if tail == 0:
        return ids[:head]
    return ids[:head] + ids[-tail:]


def encode_title(vocab: Vocab, title: str) -> list[int]:
    return vocab.encode(preprocess(title), max_len=TITLE_MAX)


def encode_description(vocab: Vocab, description: str) -> list[int]:
    return truncate_head_tail(vocab.encode(preprocess(description)), DESC_HEAD, DESC_TAIL)


def encode_texts(
    vocab: Vocab, titles: Sequence[str], descriptions: Sequence[str]
) -> tuple[list[list[int]], list[list[int]]]:
    title_ids = [encode_title(vocab, title) for title in titles]
    desc_ids = [encode_description(vocab, description) for description in descriptions]
    return title_ids, desc_ids


class EffortDataset(Dataset):
    def __init__(
        self,
        title_ids: list[list[int]],
        desc_ids: list[list[int]],
        metadata: np.ndarray,
        targets: np.ndarray | None = None,
    ) -> None:
        sizes = {len(title_ids), len(desc_ids), len(metadata)}
        if targets is not None:
            sizes.add(len(targets))
        if len(sizes) != 1:
            raise ValueError("title_ids, desc_ids, metadata and targets must have the same length")
        if metadata.ndim != 2:
            raise ValueError("metadata must be a 2-D array")
        self.title_ids = title_ids
        self.desc_ids = desc_ids
        self.metadata = metadata.astype(np.float32)
        self.targets = None if targets is None else np.asarray(targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.title_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "title": torch.tensor(self.title_ids[index], dtype=torch.long),
            "desc": torch.tensor(self.desc_ids[index], dtype=torch.long),
            "meta": torch.from_numpy(self.metadata[index]),
        }
        if self.targets is not None:
            item["target"] = torch.tensor(self.targets[index], dtype=torch.float32)
        return item


def pad_batch(sequences: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max([len(sequence) for sequence in sequences] + [1])
    ids = torch.full((len(sequences), longest), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(sequences), longest), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        ids[row, : len(sequence)] = sequence
        mask[row, : len(sequence)] = True
    return ids, mask


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    title, title_mask = pad_batch([item["title"] for item in batch])
    desc, desc_mask = pad_batch([item["desc"] for item in batch])
    out = {
        "title": title,
        "title_mask": title_mask,
        "desc": desc,
        "desc_mask": desc_mask,
        "meta": torch.stack([item["meta"] for item in batch]).to(torch.float32),
    }
    if "target" in batch[0]:
        out["target"] = torch.stack([item["target"] for item in batch])
    return out
