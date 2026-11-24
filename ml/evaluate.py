from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from ml.metrics import compute_metrics

LOG_COLUMNS = [
    "exp_id",
    "run_id",
    "date",
    "member",
    "model",
    "what_changed",
    "data_version",
    "config_hash",
    "git_sha",
    "seed",
    "split",
    "mae_h",
    "mdae_h",
    "rmse_h",
    "mae_log",
    "spearman",
    "tier_f1",
    "tier_acc",
    "coverage80",
    "width80",
    "params",
    "size_mb",
    "cpu_ms",
    "selected",
]
DEFAULT_LOG = Path("experiments/experiment_log.csv")


@dataclass
class Predictions:
    hours: np.ndarray
    low: np.ndarray | None = None
    high: np.ndarray | None = None


class Predictor(Protocol):
    def predict(self, df: pd.DataFrame) -> Predictions: ...


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_split(
    data_dir: Path, version: str, split: Literal["train", "val", "test"], *, final: bool = False
) -> pd.DataFrame:
    if split == "test" and not final:
        raise PermissionError("the test split is only readable with --final")
    return pd.read_parquet(Path(data_dir) / "processed" / version / f"{split}.parquet")


def _format_value(value: object) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def append_to_log(row: dict, path: Path = DEFAULT_LOG) -> None:
    if set(row) != set(LOG_COLUMNS):
        raise ValueError("row keys must equal the log columns")
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != LOG_COLUMNS:
            raise ValueError("existing log header does not match the log columns")
        write_header = False
    else:
        write_header = True
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if write_header:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([_format_value(row[column]) for column in LOG_COLUMNS])


def evaluate(
    predictor: Predictor,
    df: pd.DataFrame,
    *,
    exp_id: str,
    run_id: str,
    member: str,
    model: str,
    what_changed: str,
    data_version: str,
    config: dict,
    seed: int,
    split: str,
    params: int = 0,
    size_mb: float = 0.0,
    selected: bool = False,
    log_path: Path = DEFAULT_LOG,
) -> dict:
    started = time.perf_counter()
    predictions = predictor.predict(df)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    metrics = compute_metrics(df["hours"].to_numpy(), predictions.hours, predictions.low, predictions.high)
    row = {
        "exp_id": exp_id,
        "run_id": run_id,
        "date": datetime.now(UTC).date().isoformat(),
        "member": member,
        "model": model,
        "what_changed": what_changed,
        "data_version": data_version,
        "config_hash": config_hash(config),
        "git_sha": git_sha(),
        "seed": seed,
        "split": split,
        **metrics,
        "params": params,
        "size_mb": size_mb,
        "cpu_ms": elapsed_ms / len(df),
        "selected": selected,
    }
    append_to_log(row, log_path)
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.evaluate")
    parser.add_argument("--baseline", choices=["median"], required=True)
    parser.add_argument("--data-version", default="v2")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--member", default="Miraxmetov Timur")
    parser.add_argument("--exp-id", default="1")
    return parser


def main(argv: list[str] | None = None) -> int:
    from ml.baselines.median import MedianBaseline

    args = build_parser().parse_args(argv)
    split = "test" if args.final else args.split
    train = load_split(args.data_dir, args.data_version, "train")
    target = load_split(args.data_dir, args.data_version, split, final=args.final)
    baseline = MedianBaseline().fit(train)
    row = evaluate(
        baseline,
        target,
        exp_id=args.exp_id,
        run_id=f"median-{args.data_version}-{split}",
        member=args.member,
        model="median",
        what_changed="constant train median baseline",
        data_version=args.data_version,
        config={"baseline": "median", "median_hours": baseline.median_hours},
        seed=0,
        split=split,
        params=baseline.params,
        log_path=args.log,
    )
    keys = ["mae_h", "mdae_h", "rmse_h", "mae_log", "spearman", "tier_f1", "tier_acc", "cpu_ms"]
    print(" ".join(f"{key}={_format_value(row[key])}" for key in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
