from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ml.config import TrainConfig, load_config
from ml.evaluate import DEFAULT_LOG, load_split
from ml.metrics import compute_metrics
from ml.nn_predictor import load_run
from ml.train import run_training

SOURCES = ("mariadb", "atlassian", "apache")
BASE_VERSION = "v2"
LOSO_EXP_ID = "10"
REFERENCE_EXP_ID = "5"
CONDITION_WITHOUT = "without_source"
CONDITION_REFERENCE = "exp5_reference"
SUMMARY_COLUMNS = [
    "source",
    "condition",
    "seed",
    "run_id",
    "n_rows",
    "mae_h",
    "mdae_h",
    "spearman",
    "coverage80",
]
METRIC_COLUMNS = ("mae_h", "mdae_h", "spearman", "coverage80")


def version_name(source: str) -> str:
    return f"{BASE_VERSION}_without_{source}"


def build_loso_data(data_dir: Path, out_dir: Path, source: str, base_version: str = BASE_VERSION) -> str:
    train = load_split(data_dir, base_version, "train")
    val = load_split(data_dir, base_version, "val")
    version = version_name(source)
    target = Path(out_dir) / "processed" / version
    target.mkdir(parents=True, exist_ok=True)
    train[train["source"] != source].reset_index(drop=True).to_parquet(target / "train.parquet", index=False)
    val.to_parquet(target / "val.parquet", index=False)
    return version


def loso_config(base: TrainConfig, source: str, seed: int) -> TrainConfig:
    return replace(
        base,
        name=f"{base.name}_without_{source}",
        data_version=version_name(source),
        exp_id=LOSO_EXP_ID,
        what_changed=f"CNN trained without {source}",
        seed=seed,
    )


def run_seed(run_dir: Path) -> int:
    return int(Path(run_dir).name.rsplit("-s", 1)[1])


def summary_row(run_dir: Path, val: pd.DataFrame, source: str, condition: str) -> dict:
    held_out = val[val["source"] == source].reset_index(drop=True)
    predictions = load_run(run_dir).predict(held_out)
    metrics = compute_metrics(
        held_out["hours"].to_numpy(dtype=float), predictions.hours, predictions.low, predictions.high
    )
    row = {
        "source": source,
        "condition": condition,
        "seed": run_seed(run_dir),
        "run_id": Path(run_dir).name,
        "n_rows": len(held_out),
    }
    row.update({column: metrics[column] for column in METRIC_COLUMNS})
    return row


def write_summary(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: f"{value:.4f}" if isinstance(value, float) else value for key, value in row.items()}
            )


def reference_run_ids(log_path: Path, exp_id: str = REFERENCE_EXP_ID) -> list[str]:
    log = pd.read_csv(log_path, dtype={"exp_id": str})
    selected = log[(log["exp_id"] == exp_id) & (log["split"] == "val")]
    return list(dict.fromkeys(selected["run_id"]))


def run_ablation(
    base: TrainConfig,
    *,
    data_dir: Path,
    out_dir: Path,
    runs_dir: Path,
    log_path: Path,
    seeds: list[int],
    device: str,
    summary_path: Path,
    reference_runs: list[str],
) -> list[dict]:
    val = load_split(data_dir, BASE_VERSION, "val")
    rows: list[dict] = []
    for source in SOURCES:
        build_loso_data(data_dir, out_dir, source)
        for seed in seeds:
            run_dir = run_training(
                loso_config(base, source, seed),
                data_dir=out_dir,
                runs_dir=runs_dir,
                log_path=log_path,
                device_name=device,
            )
            rows.append(summary_row(run_dir, val, source, CONDITION_WITHOUT))
        for run_id in reference_runs:
            rows.append(summary_row(Path(runs_dir) / run_id, val, source, CONDITION_REFERENCE))
        write_summary(rows, summary_path)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.ablation")
    parser.add_argument("--config", type=Path, default=Path("configs/nn_v2_cnn.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/ablations/data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--summary", type=Path, default=Path("experiments/ablation_loso.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026])
    parser.add_argument("--device", default="mps")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_ablation(
        load_config(args.config),
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        runs_dir=args.runs_dir,
        log_path=args.log,
        seeds=args.seeds,
        device=args.device,
        summary_path=args.summary,
        reference_runs=reference_run_ids(args.log),
    )


if __name__ == "__main__":
    main()
