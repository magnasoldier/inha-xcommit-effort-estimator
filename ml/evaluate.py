from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ml.baselines.common import grid_search
from ml.baselines.median import MedianBaseline
from ml.metrics import compute_metrics
from ml.predictions import Predictor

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


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", choices=["median", "tfidf_ridge", "tfidf_lgbm"])
    mode.add_argument("--run", type=Path)
    parser.add_argument("--data-version", default=None)
    parser.add_argument("--what-changed", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--member", default="Miraxmetov Timur")
    parser.add_argument("--exp-id", default=None)
    return parser


DEFAULT_EXP_IDS = {"median": "1", "tfidf_ridge": "2", "tfidf_lgbm": "3"}
WHAT_CHANGED = {
    "tfidf_ridge": "TF-IDF 1-2 gram + Ridge, basic cleaning",
    "tfidf_lgbm": "shared tokenizer TF-IDF + SVD 300 + metadata + LightGBM",
}
BASELINE_SEED = 42
DEFAULT_DATA_VERSION = "v2"
SUMMARY_KEYS = ["mae_h", "mdae_h", "rmse_h", "mae_log", "spearman", "tier_f1", "tier_acc", "cpu_ms"]


def _tfidf_spec(name: str) -> tuple[Callable[[dict], Any], dict[str, list]]:
    if name == "tfidf_ridge":
        from ml.baselines.tfidf_ridge import RIDGE_GRID, TfidfRidgeBaseline

        return lambda params: TfidfRidgeBaseline(seed=BASELINE_SEED, **params), RIDGE_GRID
    from ml.baselines.tfidf_lgbm import LGBM_GRID, TfidfLgbmBaseline

    return lambda params: TfidfLgbmBaseline(seed=BASELINE_SEED, **params), LGBM_GRID


def _run_median(args: argparse.Namespace, train: pd.DataFrame, target: pd.DataFrame, split: str) -> dict:
    baseline = MedianBaseline().fit(train)
    return evaluate(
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


def _run_tfidf(args: argparse.Namespace, train: pd.DataFrame, target: pd.DataFrame, split: str) -> dict:
    factory, grid = _tfidf_spec(args.baseline)
    validation = target if split == "val" else load_split(args.data_dir, args.data_version, "val")
    best, results = grid_search(factory, grid, train, validation)
    for result in results:
        print(f"grid {result['params']} val_mae={result['val_mae']:.4f}")
    print(f"best {best}")
    model = factory(best).fit(train)
    return evaluate(
        model,
        target,
        exp_id=args.exp_id,
        run_id=f"{args.baseline}-{args.data_version}-{split}",
        member=args.member,
        model=args.baseline,
        what_changed=WHAT_CHANGED[args.baseline],
        data_version=args.data_version,
        config={"baseline": args.baseline, **best},
        seed=BASELINE_SEED,
        split=split,
        params=model.params,
        log_path=args.log,
    )


def _run_saved(args: argparse.Namespace, target: pd.DataFrame, split: str, config: dict) -> dict:
    from ml.nn_predictor import load_run

    run_dir = Path(args.run)
    return evaluate(
        load_run(run_dir),
        target,
        exp_id=args.exp_id,
        run_id=config["run_id"],
        member=args.member,
        model=config["model"],
        what_changed=args.what_changed,
        data_version=args.data_version,
        config=config["config"],
        seed=config["seed"],
        split=split,
        params=config["params"],
        size_mb=(run_dir / "model.pt").stat().st_size / (1024 * 1024),
        log_path=args.log,
    )


def _main_saved_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if args.exp_id is None or args.what_changed is None:
        parser.error("--run requires --exp-id and --what-changed")
    config = json.loads((Path(args.run) / "model_config.json").read_text(encoding="utf-8"))
    if args.data_version is not None and args.data_version != config["data_version"]:
        parser.error(f"--data-version {args.data_version} does not match the run's {config['data_version']}")
    args.data_version = config["data_version"]
    split = "test" if args.final else args.split
    target = load_split(args.data_dir, args.data_version, split, final=args.final)
    return _run_saved(args, target, split, config)


def _main_baseline(args: argparse.Namespace) -> dict:
    if args.exp_id is None:
        args.exp_id = DEFAULT_EXP_IDS[args.baseline]
    if args.data_version is None:
        args.data_version = DEFAULT_DATA_VERSION
    split = "test" if args.final else args.split
    train = load_split(args.data_dir, args.data_version, "train")
    target = load_split(args.data_dir, args.data_version, split, final=args.final)
    run = _run_median if args.baseline == "median" else _run_tfidf
    return run(args, train, target, split)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    row = _main_saved_run(args, parser) if args.run is not None else _main_baseline(args)
    print(" ".join(f"{key}={_format_value(row[key])}" for key in SUMMARY_KEYS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
