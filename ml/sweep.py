from __future__ import annotations

import argparse
import csv
import math
import random
import time
from dataclasses import replace
from pathlib import Path

from ml.config import TrainConfig, load_config
from ml.evaluate import DEFAULT_LOG
from ml.train import run_training

SWEEP_SEED = 2026
SWEEP_SIZE = 30
TOP_K = 3
STAGE_ONE_SEED = 13
STAGE_TWO_SEEDS = (42, 2026)
SWEEP_EXP_ID = "8"
BASE_CONFIG = Path("configs/nn_v2_cnn.yaml")
RESULTS_PATH = Path("experiments/sweep_results.csv")
TOP_PATH = Path("experiments/sweep_top.csv")

LR_RANGE = (3e-4, 5e-3)
WEIGHT_DECAY_RANGE = (1e-5, 1e-3)
CHOICES: dict[str, tuple] = {
    "v2_dropout": (0.1, 0.2, 0.3, 0.4, 0.5),
    "embed_dim": (64, 128, 192),
    "filters": (64, 128, 192),
    "title_kernels": ((2, 3), (2, 3, 4), (1, 2, 3)),
    "desc_kernels": ((3, 5), (3, 5, 7), (3, 5, 7, 9)),
    "meta_hidden": (32, 64, 128),
    "batch_size": (32, 64, 128),
}
PARAM_NAMES = ("lr", "weight_decay", *CHOICES)
KERNEL_PARAMS = ("title_kernels", "desc_kernels")
METRIC_COLUMNS = ("val_mae_h", "val_mdae_h", "params", "cpu_ms", "best_epoch")
RESULT_COLUMNS = ["k", "run_id", "seed", *PARAM_NAMES, *METRIC_COLUMNS]
TOP_COLUMNS = ["rank", "k", "seed", "run_id", "val_mae_h", "val_mdae_h", "tier_f1", "params", "cpu_ms"]


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    return float(f"{math.exp(rng.uniform(math.log(low), math.log(high))):.4g}")


def sample_params(rng: random.Random) -> dict:
    params: dict = {
        "lr": log_uniform(rng, *LR_RANGE),
        "weight_decay": log_uniform(rng, *WEIGHT_DECAY_RANGE),
    }
    for name, options in CHOICES.items():
        params[name] = rng.choice(options)
    return params


def sample_space(count: int = SWEEP_SIZE, seed: int = SWEEP_SEED) -> list[dict]:
    rng = random.Random(seed)
    return [sample_params(rng) for _ in range(count)]


def format_kernels(kernels: tuple[int, ...]) -> str:
    return "-".join(str(value) for value in kernels)


def parse_kernels(text: str) -> tuple[int, ...]:
    return tuple(int(value) for value in text.split("-"))


def summarise(params: dict) -> str:
    return (
        f"lr={params['lr']:g} wd={params['weight_decay']:g} do={params['v2_dropout']:g} "
        f"emb={params['embed_dim']} f={params['filters']} "
        f"tk={format_kernels(params['title_kernels'])} dk={format_kernels(params['desc_kernels'])} "
        f"mh={params['meta_hidden']} bs={params['batch_size']}"
    )


def build_config(base: TrainConfig, params: dict, k: int, seed: int, what_changed: str) -> TrainConfig:
    return replace(
        base,
        name=f"{base.name}_sweep{k:02d}",
        exp_id=SWEEP_EXP_ID,
        what_changed=what_changed,
        seed=seed,
        **params,
    )


def row_to_params(row: dict) -> dict:
    params: dict = {"lr": float(row["lr"]), "weight_decay": float(row["weight_decay"])}
    for name, options in CHOICES.items():
        params[name] = parse_kernels(row[name]) if name in KERNEL_PARAMS else type(options[0])(row[name])
    return params


def params_to_row(params: dict) -> dict:
    return {name: format_kernels(value) if name in KERNEL_PARAMS else value for name, value in params.items()}


def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_row(path: Path, columns: list[str], row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def pending_indices(count: int, done_rows: list[dict]) -> list[int]:
    done = {int(row["k"]) for row in done_rows}
    return [k for k in range(1, count + 1) if k not in done]


def top_configs(rows: list[dict], count: int = TOP_K) -> list[dict]:
    return sorted(rows, key=lambda row: (float(row["val_mae_h"]), int(row["k"])))[:count]


def best_epoch(run_dir: Path) -> int:
    with (Path(run_dir) / "train_log.csv").open(newline="", encoding="utf-8") as handle:
        epochs = list(csv.DictReader(handle))
    return int(min(epochs, key=lambda entry: float(entry["val_mae_h"]))["epoch"])


def logged_row(log_path: Path, run_id: str) -> dict:
    matches = [row for row in read_rows(log_path) if row["run_id"] == run_id]
    return matches[-1]


def train_one(
    config: TrainConfig, data_dir: Path, runs_dir: Path, log_path: Path, device: str
) -> tuple[Path, dict]:
    run_dir = run_training(
        config, data_dir=data_dir, runs_dir=runs_dir, log_path=log_path, device_name=device
    )
    return run_dir, logged_row(log_path, Path(run_dir).name)


def run_stage_one(
    base: TrainConfig,
    *,
    data_dir: Path,
    runs_dir: Path,
    log_path: Path,
    results_path: Path,
    device: str,
    limit: int | None = None,
) -> int:
    space = sample_space()
    todo = pending_indices(len(space), read_rows(results_path))
    if limit is not None:
        todo = todo[:limit]
    for k in todo:
        params = space[k - 1]
        what_changed = f"sweep {k}/{len(space)}: {summarise(params)}"
        config = build_config(base, params, k, STAGE_ONE_SEED, what_changed)
        run_dir, logged = train_one(config, data_dir, runs_dir, log_path, device)
        row = {"k": k, "run_id": Path(run_dir).name, "seed": STAGE_ONE_SEED, **params_to_row(params)}
        row.update(
            {
                "val_mae_h": logged["mae_h"],
                "val_mdae_h": logged["mdae_h"],
                "params": logged["params"],
                "cpu_ms": logged["cpu_ms"],
                "best_epoch": best_epoch(run_dir),
            }
        )
        append_row(results_path, RESULT_COLUMNS, row)
    return len(todo)


def run_stage_two(
    base: TrainConfig,
    *,
    data_dir: Path,
    runs_dir: Path,
    log_path: Path,
    results_path: Path,
    top_path: Path,
    device: str,
    limit: int | None = None,
) -> int:
    stage_one = read_rows(results_path)
    done = {(row["k"], row["seed"]) for row in read_rows(top_path)}
    winners = top_configs(stage_one)
    jobs = [
        (rank, row, seed)
        for rank, row in enumerate(winners, start=1)
        for seed in STAGE_TWO_SEEDS
        if (row["k"], str(seed)) not in done
    ]
    if limit is not None:
        jobs = jobs[:limit]
    for rank, row, seed in jobs:
        params = row_to_params(row)
        config = build_config(base, params, int(row["k"]), seed, f"sweep top {rank} seed {seed}")
        run_dir, logged = train_one(config, data_dir, runs_dir, log_path, device)
        append_row(
            top_path,
            TOP_COLUMNS,
            {
                "rank": rank,
                "k": row["k"],
                "seed": seed,
                "run_id": Path(run_dir).name,
                "val_mae_h": logged["mae_h"],
                "val_mdae_h": logged["mdae_h"],
                "tier_f1": logged["tier_f1"],
                "params": logged["params"],
                "cpu_ms": logged["cpu_ms"],
            },
        )
    return len(jobs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.sweep")
    parser.add_argument("--stage", choices=("1", "2", "all"), default="all")
    parser.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--top", type=Path, default=TOP_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    base = load_config(args.base_config)
    started = time.perf_counter()
    common = {
        "data_dir": args.data_dir,
        "runs_dir": args.runs_dir,
        "log_path": args.log,
        "results_path": args.results,
        "device": args.device,
        "limit": args.limit,
    }
    if args.stage in ("1", "all"):
        print(f"stage 1 runs: {run_stage_one(base, **common)}")
    if args.stage in ("2", "all"):
        print(f"stage 2 runs: {run_stage_two(base, top_path=args.top, **common)}")
    print(f"total_seconds {time.perf_counter() - started:.1f}")


if __name__ == "__main__":
    main()
