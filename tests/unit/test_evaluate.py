import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml import evaluate as evaluate_module
from ml.baselines.median import MedianBaseline
from ml.config import TrainConfig
from ml.evaluate import LOG_COLUMNS, append_to_log, config_hash, evaluate, git_sha, load_split, main
from ml.train import run_training
from xcommit_core.features import SOURCES

REPO_ROOT = Path(__file__).resolve().parents[2]


def make_row(**overrides: object) -> dict:
    row: dict = dict.fromkeys(LOG_COLUMNS, "x")
    row.update(overrides)
    return row


def read_rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as handle:
        return list(csv.reader(handle))


def test_config_hash_is_order_independent() -> None:
    first = config_hash({"a": 1, "b": 2})
    assert first == config_hash({"b": 2, "a": 1})
    assert len(first) == 12
    int(first, 16)


def test_append_creates_file_with_header(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    append_to_log(make_row(), path)
    rows = read_rows(path)
    assert rows[0] == LOG_COLUMNS
    assert len(rows) == 2


def test_append_twice_gives_two_data_rows(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    append_to_log(make_row(), path)
    append_to_log(make_row(), path)
    assert len(read_rows(path)) == 3


def test_append_formats_floats_and_nan(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    append_to_log(make_row(mae_h=1.23456789, coverage80=math.nan), path)
    header, data = read_rows(path)
    record = dict(zip(header, data, strict=True))
    assert record["mae_h"] == "1.2346"
    assert record["coverage80"] == ""


def test_append_rejects_wrong_keys(tmp_path: Path) -> None:
    row = make_row()
    del row["mae_h"]
    with pytest.raises(ValueError):
        append_to_log(row, tmp_path / "log.csv")
    with pytest.raises(ValueError):
        append_to_log(make_row(extra=1), tmp_path / "log.csv")


def test_append_rejects_foreign_header(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    path.write_text("a,b,c\n")
    with pytest.raises(ValueError):
        append_to_log(make_row(), path)


def test_load_split_guards_test(tmp_path: Path) -> None:
    folder = tmp_path / "processed" / "v2"
    folder.mkdir(parents=True)
    frame = pd.DataFrame({"hours": [1.0, 2.0]})
    frame.to_parquet(folder / "train.parquet")
    frame.to_parquet(folder / "test.parquet")
    assert len(load_split(tmp_path, "v2", "train")) == 2
    with pytest.raises(PermissionError):
        load_split(tmp_path, "v2", "test")
    assert len(load_split(tmp_path, "v2", "test", final=True)) == 2


def test_committed_log_header_matches_columns() -> None:
    rows = read_rows(REPO_ROOT / "experiments" / "experiment_log.csv")
    assert rows[0] == LOG_COLUMNS


def test_median_baseline_predicts_constant() -> None:
    baseline = MedianBaseline().fit(pd.DataFrame({"hours": [1.0, 2.0, 10.0]}))
    predictions = baseline.predict(pd.DataFrame({"hours": [5.0, 6.0, 7.0, 8.0]}))
    assert predictions.hours.tolist() == [2.0] * 4
    assert predictions.low is None
    assert predictions.high is None
    assert baseline.params == 1


def test_evaluate_end_to_end(tmp_path: Path) -> None:
    baseline = MedianBaseline().fit(pd.DataFrame({"hours": [2.0, 2.0, 2.0]}))
    frame = pd.DataFrame({"hours": [1.0, 2.0, 3.0, 10.0]})
    log = tmp_path / "log.csv"
    row = evaluate(
        baseline,
        frame,
        exp_id="1",
        run_id="r1",
        member="Tester",
        model="median",
        what_changed="baseline",
        data_version="v2",
        config={"k": 1},
        seed=0,
        split="val",
        params=1,
        log_path=log,
    )
    assert row["mae_h"] == 2.5
    assert row["split"] == "val"
    assert row["exp_id"] == "1"
    assert math.isnan(row["coverage80"])
    assert len(read_rows(log)) == 2


def test_main_runs_median_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "data" / "processed" / "v2"
    folder.mkdir(parents=True)
    pd.DataFrame({"hours": [1.0, 2.0, 3.0]}).to_parquet(folder / "train.parquet")
    pd.DataFrame({"hours": [2.0, 4.0]}).to_parquet(folder / "val.parquet")
    log = tmp_path / "log.csv"
    code = main(["--baseline", "median", "--data-dir", str(tmp_path / "data"), "--log", str(log)])
    assert code == 0
    assert "mae_h=1.0000" in capsys.readouterr().out
    assert len(read_rows(log)) == 2


def test_main_final_reads_test_split(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "processed" / "v2"
    folder.mkdir(parents=True)
    frame = pd.DataFrame({"hours": [1.0, 2.0, 3.0]})
    frame.to_parquet(folder / "train.parquet")
    frame.to_parquet(folder / "test.parquet")
    log = tmp_path / "log.csv"
    args = ["--baseline", "median", "--data-dir", str(tmp_path / "data"), "--log", str(log)]
    with pytest.raises(PermissionError):
        main([*args, "--split", "test"])
    assert main([*args, "--final"]) == 0
    assert read_rows(log)[1][10] == "test"


def test_git_sha_unknown_when_git_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(evaluate_module.subprocess, "run", raise_missing)
    assert git_sha() == "unknown"


WORDS = ["fix", "crash", "login", "database", "index", "query", "timeout", "cache", "build", "ui"]


def make_text_frame(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        words = rng.choice(WORDS, size=6)
        rows.append(
            {
                "issue_id": f"X-{seed}-{index:04d}",
                "source": SOURCES[index % 3],
                "project": "P",
                "title": " ".join(words[:3]),
                "description": " ".join(words) + " see https://example.org/a",
                "issue_type": ["Bug", "Task"][index % 2],
                "priority": ["High", "Low", "Medium"][index % 3],
                "hours": float(np.exp(rng.uniform(np.log(0.5), np.log(30)))),
                "tier": "S",
                "created": "2020-01-01",
                "cluster_id": index,
                "n_worklogs": 1,
                "n_loggers": 1,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def saved_run(tmp_path: Path) -> tuple[Path, Path]:
    processed = tmp_path / "data" / "processed" / "v2"
    processed.mkdir(parents=True)
    make_text_frame(80, 1).to_parquet(processed / "train.parquet")
    make_text_frame(40, 2).to_parquet(processed / "val.parquet")
    config = TrainConfig(
        name="tiny", embed_dim=8, hidden_dim=16, batch_size=16, max_epochs=1, min_freq=1, seed=7
    )
    run_dir = run_training(
        config,
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        log_path=tmp_path / "train_log.csv",
    )
    return run_dir, tmp_path / "data"


def run_args(run_dir: Path, data_dir: Path, log: Path, *extra: str) -> list[str]:
    return [
        "--run",
        str(run_dir),
        "--exp-id",
        "4",
        "--what-changed",
        "tiny run",
        "--data-dir",
        str(data_dir),
        "--log",
        str(log),
        *extra,
    ]


def test_main_scores_saved_run_on_val(saved_run: tuple[Path, Path], tmp_path: Path) -> None:
    run_dir, data_dir = saved_run
    config = json.loads((run_dir / "model_config.json").read_text())
    log = tmp_path / "log.csv"
    assert main(run_args(run_dir, data_dir, log)) == 0
    header, row = read_rows(log)
    record = dict(zip(header, row, strict=True))
    assert record["run_id"] == config["run_id"]
    assert record["seed"] == str(config["seed"])
    assert record["params"] == str(config["params"])
    assert record["split"] == "val"
    assert record["exp_id"] == "4"
    assert record["coverage80"] != ""
    assert float(record["size_mb"]) > 0


def test_main_saved_run_final_requires_test_parquet(saved_run: tuple[Path, Path], tmp_path: Path) -> None:
    run_dir, data_dir = saved_run
    log = tmp_path / "log.csv"
    with pytest.raises(FileNotFoundError):
        main(run_args(run_dir, data_dir, log, "--final"))
    assert not log.exists()


def test_baseline_and_run_are_exclusive(saved_run: tuple[Path, Path], tmp_path: Path) -> None:
    run_dir, data_dir = saved_run
    with pytest.raises(SystemExit):
        main(run_args(run_dir, data_dir, tmp_path / "log.csv", "--baseline", "median"))


def test_saved_run_data_version_mismatch(saved_run: tuple[Path, Path], tmp_path: Path) -> None:
    run_dir, data_dir = saved_run
    with pytest.raises(SystemExit):
        main(run_args(run_dir, data_dir, tmp_path / "log.csv", "--data-version", "v3"))
