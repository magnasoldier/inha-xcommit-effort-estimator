from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from xcommit_core.vocab import PAD_ID, Vocab

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_folder(path: str | Path) -> Path:
    folder = Path(path)
    if not folder.is_absolute():
        folder = REPO_ROOT / folder
    if not (folder / "vectors.npy").is_file() or not (folder / "tokens.json").is_file():
        raise FileNotFoundError(f"word2vec folder {folder} not found; run python -m ml.pretrain_w2v first")
    return folder


def load_vectors(folder: Path) -> tuple[np.ndarray, list[str], str]:
    folder = Path(folder)
    vectors_path = folder / "vectors.npy"
    vectors = np.load(vectors_path)
    tokens = json.loads((folder / "tokens.json").read_text(encoding="utf-8"))
    if len(tokens) != vectors.shape[0]:
        raise ValueError(f"{folder}: {len(tokens)} tokens but {vectors.shape[0]} vectors")
    return vectors, tokens, hashlib.sha256(vectors_path.read_bytes()).hexdigest()


def initialise_embedding(embedding: nn.Embedding, vocab: Vocab, folder: Path) -> dict:
    folder = resolve_folder(folder)
    vectors, tokens, digest = load_vectors(folder)
    if vectors.shape[1] != embedding.embedding_dim:
        raise ValueError(
            f"embed_dim {embedding.embedding_dim} does not match word2vec dim {vectors.shape[1]} in {folder}"
        )
    source_index = {token: position for position, token in enumerate(tokens)}
    matched = 0
    with torch.no_grad():
        for token, target_id in vocab.token_to_id.items():
            position = source_index.get(token)
            if target_id == PAD_ID or position is None:
                continue
            embedding.weight[target_id] = torch.from_numpy(vectors[position])
            matched += 1
        embedding.weight[PAD_ID] = 0.0
    return {
        "path": str(folder),
        "vectors_sha256": digest,
        "initialised_tokens": matched,
        "coverage": matched / max(len(vocab) - 1, 1),
    }
