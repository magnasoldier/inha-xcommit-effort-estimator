from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import resource
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.config import TrainConfig, load_config
from ml.conformal import calibrate
from ml.data import DESC_HEAD, DESC_TAIL, TITLE_MAX, EffortDataset, collate, encode_texts
from ml.embedding_init import initialise_embedding
from ml.evaluate import DEFAULT_LOG, config_hash, evaluate, git_sha, load_split
from ml.metrics import compute_metrics
from ml.models.nn_v1 import count_parameters
from ml.models.registry import build_model
from ml.nn_predictor import NNPredictor, load_run
from ml.seed import pick_device, set_seed
from xcommit_core.features import (
    FEATURE_LAYOUT,
    ISSUE_TYPES,
    METADATA_DIM,
    PRIORITIES,
    SOURCES,
    fit_scaler,
    metadata_matrix,
    one_hot,
    raw_features,
)
from xcommit_core.tokenizer import preprocess
from xcommit_core.version import PREPROCESS_VERSION
from xcommit_core.vocab import Vocab

SOURCE_MASK_PROBABILITY = 0.3
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
GOLDEN_ROWS = 50
MEMBER = "Kinzyabulatov Marat"
TEST_IDS_PATH = Path(__file__).resolve().parent.parent / "data" / "splits" / "test_ids.txt"
TRAIN_LOG_COLUMNS = ["epoch", "train_loss", "val_loss", "val_mae_h", "lr", "seconds"]
UNKNOWN_SOURCE_ONE_HOT = torch.tensor(one_hot("unknown", SOURCES), dtype=torch.float32)


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def target_from_hours(hours: np.ndarray, loss_name: str) -> np.ndarray:
    return np.log1p(hours) if loss_name == "huber_log" else np.asarray(hours, dtype=np.float64)


def make_loss(loss_name: str) -> nn.Module:
    if loss_name == "huber_log":
        return nn.SmoothL1Loss(beta=0.5)
    return nn.MSELoss()


def target_name(loss_name: str) -> str:
    return "log1p_hours" if loss_name == "huber_log" else "hours"


def arch_for(config: TrainConfig, vocab_size: int) -> dict:
    arch = base_arch_for(config, vocab_size)
    if config.v2_dropout is not None and config.model in ("nn_v2_cnn", "nn_v2_bilstm"):
        arch["dropout"] = config.v2_dropout
    return arch


def base_arch_for(config: TrainConfig, vocab_size: int) -> dict:
    if config.model == "nn_v2_cnn":
        return {
            "vocab_size": vocab_size,
            "meta_dim": METADATA_DIM,
            "embed_dim": config.embed_dim,
            "filters": config.filters,
            "title_kernels": list(config.title_kernels),
            "desc_kernels": list(config.desc_kernels),
            "meta_hidden": config.meta_hidden,
        }
    if config.model == "nn_v2_bilstm":
        return {
            "vocab_size": vocab_size,
            "meta_dim": METADATA_DIM,
            "embed_dim": config.embed_dim,
            "lstm_hidden": config.lstm_hidden,
            "attention_dim": config.attention_dim,
            "meta_hidden": config.meta_hidden,
        }
    return {
        "vocab_size": vocab_size,
        "meta_dim": METADATA_DIM,
        "embed_dim": config.embed_dim,
        "hidden_dim": config.hidden_dim,
        "dropout": config.dropout,
    }


def mask_sources(meta: torch.Tensor, generator: torch.Generator, probability: float) -> torch.Tensor:
    selected = torch.rand(meta.shape[0], generator=generator) < probability
    masked = meta.clone()
    masked[selected, -len(SOURCES) :] = UNKNOWN_SOURCE_ONE_HOT
    return masked


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value for key, value in batch.items() if key != "target"}


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    grad_clip: float,
    mask_generator: torch.Generator,
    device: torch.device,
) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch["meta"] = mask_sources(batch["meta"], mask_generator, SOURCE_MASK_PROBABILITY)
        batch = to_device(batch, device)
        optimizer.zero_grad()
        loss = criterion(model(**model_inputs(batch)), batch["target"])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(batch["target"])
        count += len(batch["target"])
    return total / max(count, 1)


def validation_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for batch in loader:
            batch = to_device(batch, device)
            loss = criterion(model(**model_inputs(batch)), batch["target"])
            total += loss.item() * len(batch["target"])
            count += len(batch["target"])
    return total / max(count, 1)


def write_train_log(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_ids_sha256() -> str:
    return hashlib.sha256(TEST_IDS_PATH.read_bytes()).hexdigest()


def golden_parity(run_dir: Path, val: pd.DataFrame) -> list[dict]:
    rows = val.sort_values("issue_id").head(GOLDEN_ROWS).reset_index(drop=True)
    predictor = load_run(run_dir)
    title_ids, desc_ids, metadata = predictor.encode(rows)
    predictions = predictor.predict(rows)
    entries = []
    for index, row in rows.iterrows():
        entries.append(
            {
                "inputs": {
                    "title": row["title"],
                    "description": row["description"],
                    "issue_type": row["issue_type"],
                    "priority": row["priority"],
                    "source": "unknown",
                },
                "expected": {
                    "title_ids": title_ids[index],
                    "desc_ids": desc_ids[index],
                    "metadata": [float(value) for value in metadata[index]],
                    "hours": float(predictions.hours[index]),
                    "low": float(predictions.low[index]),
                    "high": float(predictions.high[index]),
                },
            }
        )
    return entries


def run_training(
    config: TrainConfig,
    *,
    data_dir: Path,
    runs_dir: Path,
    log_path: Path,
    device_name: str = "cpu",
) -> Path:
    started = time.perf_counter()
    device = pick_device(device_name)
    set_seed(config.seed)
    train = load_split(data_dir, config.data_version, "train")
    val = load_split(data_dir, config.data_version, "val")

    vocab = Vocab.build(
        (
            tokens
            for title, description in zip(train["title"], train["description"], strict=True)
            for tokens in (preprocess(title), preprocess(description))
        ),
        min_freq=config.min_freq,
        max_size=config.max_vocab,
    )
    scaler = fit_scaler(
        [
            raw_features(title, description)
            for title, description in zip(train["title"], train["description"], strict=True)
        ]
    )

    titles, descriptions = train["title"].tolist(), train["description"].tolist()
    train_title_ids, train_desc_ids = encode_texts(vocab, titles, descriptions)
    train_meta = metadata_matrix(
        titles,
        descriptions,
        train["issue_type"].tolist(),
        train["priority"].tolist(),
        train["source"].tolist(),
        scaler,
    )
    train_targets = target_from_hours(train["hours"].to_numpy(dtype=float), config.loss)
    train_set = EffortDataset(train_title_ids, train_desc_ids, train_meta, train_targets)
    loader_generator = torch.Generator().manual_seed(config.seed)
    mask_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=len(train_set) % config.batch_size == 1,
        generator=loader_generator,
        collate_fn=collate,
        num_workers=0,
    )

    arch = arch_for(config, len(vocab))
    model = build_model(config.model, arch)
    embedding_info = (
        initialise_embedding(model.embedding, vocab, Path(config.embedding_init))
        if config.embedding_init
        else None
    )
    model = model.to(device)
    predictor = NNPredictor(model, vocab, scaler, None, target_name(config.loss))
    val_title_ids, val_desc_ids, val_meta = predictor.encode(val)
    val_targets = target_from_hours(val["hours"].to_numpy(dtype=float), config.loss)
    val_loader = DataLoader(
        EffortDataset(val_title_ids, val_desc_ids, val_meta, val_targets),
        batch_size=256,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )
    val_hours = val["hours"].to_numpy(dtype=float)

    criterion = make_loss(config.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE
    )

    best_mae, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    log_rows: list[dict[str, float]] = []
    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, config.grad_clip, mask_generator, device
        )
        val_loss = validation_loss(model, val_loader, criterion, device)
        val_mae = float(np.mean(np.abs(predictor.predict_hours(val) - val_hours)))
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mae)
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae_h": val_mae,
                "lr": learning_rate,
                "seconds": time.perf_counter() - epoch_started,
            }
        )
        print(
            f"epoch {epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_mae_h={val_mae:.4f} lr={learning_rate:.2e}"
        )
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    val_predictions = predictor.predict_hours(val)
    calibration = calibrate(val_hours, val_predictions)
    predictor.calibration = calibration
    final = predictor.predict(val)
    val_metrics = compute_metrics(val_hours, final.hours, final.low, final.high)

    created_at = datetime.now(UTC)
    run_id = f"{created_at:%Y%m%d-%H%M%S}-{config.name}-s{config.seed}"
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    effective = config.to_dict()
    params = count_parameters(model)

    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, run_dir / "model.pt")
    vocab.save(run_dir / "vocab.json")
    scaler.save(run_dir / "metadata_scaler.json")
    model_config = {
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "model": config.model,
        "arch": arch,
        "max_lengths": {"title": TITLE_MAX, "desc_head": DESC_HEAD, "desc_tail": DESC_TAIL},
        "feature_layout": list(FEATURE_LAYOUT),
        "enums": {
            "issue_types": list(ISSUE_TYPES),
            "priorities": list(PRIORITIES),
            "sources": list(SOURCES),
        },
        "target": target_name(config.loss),
        "loss": config.loss,
        "conformal": calibration,
        "preprocess_version": PREPROCESS_VERSION,
        "data_version": config.data_version,
        "test_ids_sha256": test_ids_sha256(),
        "git_sha": git_sha(),
        "config": effective,
        "config_hash": config_hash(effective),
        "seed": config.seed,
        "device": device.type,
        "best_epoch": best_epoch,
        "params": params,
        "val_metrics": val_metrics,
    }
    if embedding_info is not None:
        model_config["embedding_init"] = embedding_info
    (run_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    write_train_log(run_dir / "train_log.csv", log_rows)
    (run_dir / "golden_parity.json").write_text(
        json.dumps(golden_parity(run_dir, val), indent=2), encoding="utf-8"
    )

    row = evaluate(
        load_run(run_dir),
        val,
        exp_id=config.exp_id,
        run_id=run_id,
        member=MEMBER,
        model=config.model,
        what_changed=config.what_changed,
        data_version=config.data_version,
        config=effective,
        seed=config.seed,
        split="val",
        params=params,
        size_mb=(run_dir / "model.pt").stat().st_size / (1024 * 1024),
        log_path=log_path,
    )
    print(f"run_dir {run_dir}")
    print(f"best_epoch {best_epoch}")
    print("val_metrics " + json.dumps({key: round(value, 4) for key, value in val_metrics.items()}))
    print(f"logged cpu_ms={row['cpu_ms']:.4f}")
    print(f"total_seconds {time.perf_counter() - started:.1f} peak_rss_mb {peak_rss_mb():.0f}")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.train")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    overrides: dict[str, int] = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.max_epochs is not None:
        overrides["max_epochs"] = args.max_epochs
    if overrides:
        config = replace(config, **overrides)
    run_training(
        config,
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        log_path=args.log,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
