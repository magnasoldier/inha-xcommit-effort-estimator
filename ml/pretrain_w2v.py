from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml.evaluate import load_split
from ml.seed import pick_device, set_seed
from xcommit_core.tokenizer import preprocess
from xcommit_core.vocab import PAD

SOURCES = ("mariadb", "atlassian", "apache")
PROBE_WORDS = (
    "deadlock",
    "crash",
    "typo",
    "upgrade",
    "documentation",
    "replication",
    "timeout",
    "ui",
    "test",
    "memory",
)
NEIGHBOURS = 5
SUBSAMPLE_T = 1e-5
CHUNK_TOKENS = 2_000_000
PAD_INDEX = 0


def read_unlabeled(data_dir: Path) -> list[dict]:
    records = []
    for source in SOURCES:
        path = data_dir / "raw" / source / "unlabeled.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return records


def excluded_ids(data_dir: Path, data_version: str) -> set[str]:
    test_ids = (data_dir / "splits" / "test_ids.txt").read_text(encoding="utf-8").split()
    val_ids = load_split(data_dir, data_version, "val")["issue_id"].tolist()
    return {*test_ids, *val_ids}


def deduplicate(texts: list[str]) -> list[str]:
    seen: set[str] = set()
    unique = []
    for text in texts:
        if text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def corpus_texts(data_dir: Path, data_version: str) -> list[str]:
    blocked = excluded_ids(data_dir, data_version)
    train = load_split(data_dir, data_version, "train")
    texts = [
        text
        for record in read_unlabeled(data_dir)
        if record["issue_id"] not in blocked
        for text in (record.get("title") or "", record.get("description") or "")
    ]
    texts.extend(text for pair in zip(train["title"], train["description"], strict=True) for text in pair)
    return deduplicate([text for text in texts if text.strip()])


def build_vocabulary(documents: list[list[str]], min_count: int) -> tuple[list[str], np.ndarray]:
    counts = Counter(token for document in documents for token in document)
    frequent = sorted(
        (item for item in counts.items() if item[1] >= min_count), key=lambda item: (-item[1], item[0])
    )
    tokens = [PAD, *(token for token, _ in frequent)]
    frequencies = np.array([0, *(count for _, count in frequent)], dtype=np.int64)
    return tokens, frequencies


def flatten(documents: list[list[str]], token_index: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    ids, doc_ids = [], []
    for doc_id, document in enumerate(documents):
        known = [token_index[token] for token in document if token in token_index]
        ids.extend(known)
        doc_ids.extend([doc_id] * len(known))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(doc_ids, dtype=torch.long)


def keep_probabilities(frequencies: torch.Tensor, threshold: float = SUBSAMPLE_T) -> torch.Tensor:
    share = frequencies.double() / frequencies.sum().clamp(min=1)
    ratio = threshold / share.clamp(min=1e-12)
    return (ratio.sqrt() + ratio).clamp(max=1.0).float()


def negative_table(frequencies: torch.Tensor) -> torch.Tensor:
    weights = frequencies.double().pow(0.75)
    return (weights / weights.sum()).float()


def sample_negatives(
    distribution: torch.Tensor, count: int, negatives: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    return torch.multinomial(distribution, count * negatives, replacement=True, generator=generator).view(
        count, negatives
    )


def window_pairs(
    ids: torch.Tensor, doc_ids: torch.Tensor, window: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    reach = torch.randint(1, window + 1, ids.shape, generator=generator, device=ids.device)
    centers, contexts = [], []
    for offset in range(1, min(window, len(ids) - 1) + 1):
        same_doc = doc_ids[:-offset] == doc_ids[offset:]
        forward = same_doc & (reach[:-offset] >= offset)
        backward = same_doc & (reach[offset:] >= offset)
        centers.extend([ids[:-offset][forward], ids[offset:][backward]])
        contexts.extend([ids[offset:][forward], ids[:-offset][backward]])
    return torch.cat(centers), torch.cat(contexts)


class SkipGram(nn.Module):
    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab_size, dim)
        self.output = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.input.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.output.weight)

    def forward(self, centers: torch.Tensor, contexts: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        center_vectors = self.input(centers)
        positive = F.logsigmoid((center_vectors * self.output(contexts)).sum(dim=-1))
        negative = F.logsigmoid(-torch.bmm(self.output(negatives), center_vectors.unsqueeze(-1)).squeeze(-1))
        return -(positive + negative.sum(dim=-1)).mean()


def train_chunk(
    model: SkipGram,
    optimizer: torch.optim.Optimizer,
    centers: torch.Tensor,
    contexts: torch.Tensor,
    distribution: torch.Tensor,
    negatives: int,
    batch_size: int,
) -> tuple[float, int]:
    order = torch.randperm(len(centers), device=centers.device)
    centers, contexts = centers[order], contexts[order]
    total, steps = torch.zeros((), device=centers.device), 0
    for start in range(0, len(centers), batch_size):
        batch_centers = centers[start : start + batch_size]
        sampled = sample_negatives(distribution, len(batch_centers), negatives)
        optimizer.zero_grad()
        loss = model(batch_centers, contexts[start : start + batch_size], sampled)
        loss.backward()
        optimizer.step()
        total += loss.detach()
        steps += 1
    return float(total), steps


def train_epoch(
    model: SkipGram,
    optimizer: torch.optim.Optimizer,
    ids: torch.Tensor,
    doc_ids: torch.Tensor,
    keep: torch.Tensor,
    distribution: torch.Tensor,
    window: int,
    negatives: int,
    batch_size: int,
) -> tuple[float, int]:
    selected = torch.rand(ids.shape, device=ids.device) < keep[ids]
    ids, doc_ids = ids[selected], doc_ids[selected]
    loss_sum, steps, pairs = 0.0, 0, 0
    for start in range(0, len(ids), CHUNK_TOKENS):
        centers, contexts = window_pairs(
            ids[start : start + CHUNK_TOKENS], doc_ids[start : start + CHUNK_TOKENS], window
        )
        chunk_loss, chunk_steps = train_chunk(
            model, optimizer, centers, contexts, distribution, negatives, batch_size
        )
        loss_sum, steps, pairs = loss_sum + chunk_loss, steps + chunk_steps, pairs + len(centers)
    return loss_sum / max(steps, 1), pairs


def nearest_neighbours(
    vectors: np.ndarray, tokens: list[str], words: tuple[str, ...] = PROBE_WORDS, count: int = NEIGHBOURS
) -> dict[str, list[str]]:
    index = {token: position for position, token in enumerate(tokens)}
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    result = {}
    for word in words:
        if word not in index:
            continue
        scores = unit @ unit[index[word]]
        scores[[PAD_INDEX, index[word]]] = -np.inf
        result[word] = [tokens[position] for position in np.argsort(-scores)[:count]]
    return result


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pretrain(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    set_seed(args.seed)
    device = pick_device(args.device)
    texts = corpus_texts(args.data_dir, args.data_version)
    random.Random(args.seed).shuffle(texts)
    documents = [preprocess(text) for text in texts]
    tokens, frequencies = build_vocabulary(documents, args.min_count)
    ids, doc_ids = flatten(documents, {token: index for index, token in enumerate(tokens)})
    corpus = {"documents": len(documents), "tokens": int(ids.numel()), "vocab_size": len(tokens)}
    print(f"corpus {corpus}")

    ids, doc_ids = ids.to(device), doc_ids.to(device)
    frequency_tensor = torch.tensor(frequencies)
    keep = keep_probabilities(frequency_tensor).to(device)
    distribution = negative_table(frequency_tensor).to(device)
    model = SkipGram(len(tokens), args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        loss, pairs = train_epoch(
            model, optimizer, ids, doc_ids, keep, distribution, args.window, args.negatives, args.batch_size
        )
        losses.append(loss)
        print(
            f"epoch {epoch} loss={loss:.4f} pairs={pairs} seconds={time.perf_counter() - epoch_started:.0f}"
        )

    vectors = model.input.weight.detach().cpu().numpy().astype(np.float32)
    out_dir = args.out_dir / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-d{args.dim}"
    out_dir.mkdir(parents=True, exist_ok=False)
    np.save(out_dir / "vectors.npy", vectors)
    (out_dir / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    neighbours = nearest_neighbours(vectors, tokens)
    meta = {
        "corpus": corpus,
        "params": {
            "dim": args.dim,
            "window": args.window,
            "negatives": args.negatives,
            "min_count": args.min_count,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "subsample_t": SUBSAMPLE_T,
            "optimizer": "Adam",
            "data_version": args.data_version,
        },
        "seed": args.seed,
        "device": device.type,
        "vectors_sha256": sha256_file(out_dir / "vectors.npy"),
        "loss_per_epoch": losses,
        "train_seconds": time.perf_counter() - started,
        "neighbours": neighbours,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"out_dir {out_dir}")
    for word, found in neighbours.items():
        print(f"{word}: {', '.join(found)}")
    print(f"total_seconds {meta['train_seconds']:.0f}")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.pretrain_w2v")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--data-version", default="v2")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/w2v"))
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="mps")
    return parser


def main(argv: list[str] | None = None) -> None:
    pretrain(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
