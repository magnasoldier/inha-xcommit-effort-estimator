import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ml.config import TrainConfig
from ml.embedding_init import REPO_ROOT, initialise_embedding, resolve_folder
from ml.nn_predictor import load_run
from ml.train import run_training
from tests.unit.test_train import config, data_dir, train  # noqa: F401
from xcommit_core.vocab import Vocab


def write_w2v(folder: Path, tokens: list[str], dim: int) -> np.ndarray:
    folder.mkdir(parents=True)
    vectors = np.arange(1, len(tokens) * dim + 1, dtype=np.float32).reshape(len(tokens), dim)
    np.save(folder / "vectors.npy", vectors)
    (folder / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
    return vectors


def test_matched_tokens_copied_padding_zero_and_coverage(tmp_path):
    vectors = write_w2v(tmp_path / "w2v", ["<PAD>", "crash", "login"], 4)
    vocab = Vocab(["<PAD>", "<UNK>", "crash", "other"])
    embedding = nn.Embedding(4, 4, padding_idx=0)
    before_other = embedding.weight[3].clone()
    info = initialise_embedding(embedding, vocab, tmp_path / "w2v")
    assert torch.equal(embedding.weight[2], torch.from_numpy(vectors[1]))
    assert torch.equal(embedding.weight[3], before_other)
    assert torch.count_nonzero(embedding.weight[0]) == 0
    assert embedding.weight.requires_grad
    assert info["initialised_tokens"] == 1
    assert info["coverage"] == pytest.approx(1 / 3)
    assert len(info["vectors_sha256"]) == 64


def test_dim_mismatch_raises(tmp_path):
    write_w2v(tmp_path / "w2v", ["<PAD>", "crash"], 4)
    with pytest.raises(ValueError, match="does not match word2vec dim"):
        initialise_embedding(
            nn.Embedding(4, 8, padding_idx=0), Vocab(["<PAD>", "<UNK>", "crash"]), tmp_path / "w2v"
        )


def test_training_records_embedding_init_and_loads(data_dir, config, tmp_path):  # noqa: F811
    write_w2v(tmp_path / "w2v", ["<PAD>", "crash", "login", "database"], config.embed_dim)
    run_dir = train(replace(config, embedding_init=str(tmp_path / "w2v")), data_dir, tmp_path, "w")
    info = json.loads((run_dir / "model_config.json").read_text())["embedding_init"]
    assert info["initialised_tokens"] == 3
    assert 0 < info["coverage"] < 1
    assert load_run(run_dir).model.embedding.weight[0].abs().sum() == 0


def test_config_without_embedding_init_is_unchanged(data_dir, config, tmp_path):  # noqa: F811
    assert "embedding_init" not in config.to_dict()
    assert TrainConfig.from_dict(config.to_dict()) == config
    run_dir = run_training(
        config, data_dir=data_dir, runs_dir=tmp_path / "runs", log_path=tmp_path / "log.csv"
    )
    saved = json.loads((run_dir / "model_config.json").read_text())
    assert "embedding_init" not in saved
    assert "embedding_init" not in saved["config"]


def test_relative_path_resolves_from_repo_root():
    assert Path(__file__).resolve().parents[2] == REPO_ROOT
    relative = Path("artifacts") / "w2v_test_relative"
    folder = REPO_ROOT / relative
    try:
        write_w2v(folder, ["<PAD>", "crash"], 4)
        assert resolve_folder(str(relative)) == folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_missing_folder_names_path_and_command(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match=r"nope.*python -m ml\.pretrain_w2v"):
        resolve_folder(missing)
