from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd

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
