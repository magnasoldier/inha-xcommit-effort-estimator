from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluate import load_split
from ml.metrics import interval_coverage, interval_width, mae, mdae
from ml.nn_predictor import load_run
from xcommit_core.tiers import TIERS, tiers_from_hours
from xcommit_core.tokenizer import preprocess

DEFAULT_RUN_IDS = (
    "20261202-122728-nn_v2_cnn-s13",
    "20261202-123918-nn_v2_cnn-s42",
    "20261202-124335-nn_v2_cnn-s2026",
)
WORST_CASE_RUN_INDEX = 0
LENGTH_EDGES = (20, 100, 300)
LENGTH_LABELS = ("0-20", "21-100", "101-300", ">300")
GROUPINGS = ("true_tier", "source", "issue_type", "priority", "length_bucket")
STATS = ("n", "mae_h", "mdae_h", "bias_h", "coverage80", "width80")
TITLE_LIMIT = 80


def length_bucket(tokens: int) -> str:
    for edge, label in zip(LENGTH_EDGES, LENGTH_LABELS, strict=False):
        if tokens <= edge:
            return label
    return LENGTH_LABELS[-1]


def description_tokens(descriptions: pd.Series) -> list[int]:
    return [len(preprocess(text)) for text in descriptions.fillna("")]


def attach_predictions(
    frame: pd.DataFrame, hours: np.ndarray, low: np.ndarray, high: np.ndarray
) -> pd.DataFrame:
    result = frame.copy()
    result["pred"] = hours
    result["low"] = low
    result["high"] = high
    result["true_tier"] = tiers_from_hours(result["hours"].to_numpy())
    result["pred_tier"] = tiers_from_hours(hours)
    return result


def group_metrics(frame: pd.DataFrame, by: str) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for key, part in frame.groupby(by, sort=True, observed=True):
        y = part["hours"].to_numpy()
        p = part["pred"].to_numpy()
        low = part["low"].to_numpy()
        high = part["high"].to_numpy()
        table[str(key)] = {
            "n": float(len(part)),
            "mae_h": mae(y, p),
            "mdae_h": mdae(y, p),
            "bias_h": float(np.mean(p - y)),
            "coverage80": interval_coverage(y, low, high),
            "width80": interval_width(low, high),
        }
    return table


def aggregate_seeds(tables: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, dict[str, float]]]:
    merged: dict[str, dict[str, dict[str, float]]] = {}
    for key in tables[0]:
        merged[key] = {}
        for stat in STATS:
            values = np.array([table[key][stat] for table in tables])
            merged[key][stat] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return merged


def confusion_matrix(frame: pd.DataFrame) -> list[list[int]]:
    counts = pd.crosstab(frame["true_tier"], frame["pred_tier"])
    counts = counts.reindex(index=TIERS, columns=TIERS, fill_value=0)
    return counts.to_numpy().astype(int).tolist()


def worst_cases(frame: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    ranked = frame.assign(abs_error=(frame["pred"] - frame["hours"]).abs())
    return ranked.sort_values(["abs_error", "issue_id"], ascending=[False, True], kind="mergesort").head(k)


def worst_case_records(frame: pd.DataFrame, k: int = 10) -> list[dict[str, object]]:
    records = []
    for _, row in worst_cases(frame, k).iterrows():
        records.append(
            {
                "issue_id": row["issue_id"],
                "source": row["source"],
                "issue_type": row["issue_type"],
                "true_h": float(row["hours"]),
                "pred_h": float(row["pred"]),
                "low": float(row["low"]),
                "high": float(row["high"]),
                "title": str(row["title"])[:TITLE_LIMIT],
                "desc_tokens": int(row["desc_tokens"]),
            }
        )
    return records


def predict_frame(run_dir: Path, val: pd.DataFrame) -> pd.DataFrame:
    predictions = load_run(run_dir).predict(val)
    if predictions.low is None or predictions.high is None:
        raise ValueError(f"run {run_dir} has no calibrated interval")
    return attach_predictions(val, predictions.hours, predictions.low, predictions.high)


def prepare_validation(data_dir: Path, version: str) -> pd.DataFrame:
    val = load_split(data_dir, version, "val").reset_index(drop=True)
    val["desc_tokens"] = description_tokens(val["description"])
    val["length_bucket"] = [length_bucket(n) for n in val["desc_tokens"]]
    return val


def analyse(runs_dir: Path, run_ids: tuple[str, ...], data_dir: Path, version: str) -> dict[str, object]:
    val = prepare_validation(data_dir, version)
    frames = [predict_frame(Path(runs_dir) / run_id, val) for run_id in run_ids]
    groups = {by: aggregate_seeds([group_metrics(frame, by) for frame in frames]) for by in GROUPINGS}
    reference = frames[WORST_CASE_RUN_INDEX]
    reference_id = run_ids[WORST_CASE_RUN_INDEX]
    overall = aggregate_seeds([group_metrics(frame.assign(all="all"), "all") for frame in frames])["all"]
    return {
        "split": "val",
        "data_version": version,
        "run_ids": list(run_ids),
        "n_rows": len(val),
        "overall": overall,
        "groups": groups,
        "confusion_matrix": {
            "run_id": reference_id,
            "labels": list(TIERS),
            "counts": confusion_matrix(reference),
        },
        "worst_cases": {"run_id": reference_id, "rows": worst_case_records(reference)},
    }


def format_cell(stat: str, value: dict[str, float]) -> str:
    if stat == "n":
        return f"{value['mean']:.0f}"
    digits = 3 if stat == "coverage80" else 2
    return f"{value['mean']:.{digits}f} ± {value['std']:.{digits}f}"


def markdown_group_table(name: str, table: dict[str, dict[str, dict[str, float]]]) -> str:
    header = f"| {name} | n | MAE h | MdAE h | Bias h (pred - true) | Coverage80 | Width80 h |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for key, stats in table.items():
        lines.append(f"| {key} | " + " | ".join(format_cell(stat, stats[stat]) for stat in STATS) + " |")
    return "\n".join(lines)


def markdown_confusion(confusion: dict[str, object]) -> str:
    labels = confusion["labels"]
    lines = ["| true \\ predicted | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for label, row in zip(labels, confusion["counts"], strict=False):
        lines.append(f"| {label} | " + " | ".join(str(count) for count in row) + " |")
    return "\n".join(lines)


def markdown_worst(worst: dict[str, object]) -> str:
    lines = [
        "| issue_id | source | type | true h | pred h | interval h | title | desc tokens |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in worst["rows"]:
        title = row["title"].replace("|", "/")
        lines.append(
            f"| {row['issue_id']} | {row['source']} | {row['issue_type']} | {row['true_h']:.1f} | "
            f"{row['pred_h']:.1f} | {row['low']:.1f} to {row['high']:.1f} | {title} | {row['desc_tokens']} |"
        )
    return "\n".join(lines)


def render_markdown(result: dict[str, object]) -> str:
    parts = [markdown_group_table("overall", {"all": result["overall"]})]
    for by in GROUPINGS:
        parts.append(markdown_group_table(by, result["groups"][by]))
    parts.append(markdown_confusion(result["confusion_matrix"]))
    parts.append(markdown_worst(result["worst_cases"]))
    return "\n\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml.error_analysis")
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--run-ids", nargs="+", default=list(DEFAULT_RUN_IDS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--data-version", default="v2")
    parser.add_argument("--out", type=Path, default=Path("experiments/error_analysis.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = analyse(args.runs_dir, tuple(args.run_ids), args.data_dir, args.data_version)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(render_markdown(result))


if __name__ == "__main__":
    main()
