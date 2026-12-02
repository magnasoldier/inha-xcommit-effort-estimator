import csv
from pathlib import Path

import pandas as pd

from ml.ablation import (
    SOURCES,
    SUMMARY_COLUMNS,
    build_loso_data,
    loso_config,
    reference_run_ids,
    run_seed,
    version_name,
    write_summary,
)
from ml.config import TrainConfig


def frame(rows_per_source: int) -> pd.DataFrame:
    sources = [source for source in SOURCES for _ in range(rows_per_source)]
    return pd.DataFrame(
        {
            "issue_id": [f"{source}-{index}" for index, source in enumerate(sources)],
            "source": sources,
            "title": ["t"] * len(sources),
            "hours": [float(index + 1) for index in range(len(sources))],
        }
    )


def write_base(data_dir: Path) -> pd.DataFrame:
    target = data_dir / "processed" / "v2"
    target.mkdir(parents=True)
    val = frame(2)
    frame(3).to_parquet(target / "train.parquet", index=False)
    val.to_parquet(target / "val.parquet", index=False)
    return val


def test_filtered_train_has_no_held_out_source(tmp_path: Path) -> None:
    write_base(tmp_path / "data")
    for source in SOURCES:
        version = build_loso_data(tmp_path / "data", tmp_path / "out", source)
        train = pd.read_parquet(tmp_path / "out" / "processed" / version / "train.parquet")
        assert source not in set(train["source"])
        assert len(train) == 6


def test_val_is_unchanged(tmp_path: Path) -> None:
    val = write_base(tmp_path / "data")
    version = build_loso_data(tmp_path / "data", tmp_path / "out", "apache")
    written = pd.read_parquet(tmp_path / "out" / "processed" / version / "val.parquet")
    pd.testing.assert_frame_equal(written, val)


def test_no_test_file_is_created(tmp_path: Path) -> None:
    write_base(tmp_path / "data")
    for source in SOURCES:
        build_loso_data(tmp_path / "data", tmp_path / "out", source)
    assert not list((tmp_path / "out").rglob("test*"))


def test_summary_rows_have_expected_columns(tmp_path: Path) -> None:
    row = {
        "source": "apache",
        "condition": "without_source",
        "seed": 13,
        "run_id": "r-s13",
        "n_rows": 5,
        "mae_h": 1.23456,
        "mdae_h": 1.0,
        "spearman": 0.5,
        "coverage80": 0.8,
    }
    path = tmp_path / "nested" / "summary.csv"
    write_summary([row], path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == SUMMARY_COLUMNS
    assert rows[0]["mae_h"] == "1.2346"


def test_loso_config_and_helpers(tmp_path: Path) -> None:
    config = loso_config(TrainConfig(name="cnn"), "atlassian", 7)
    assert config.data_version == version_name("atlassian") == "v2_without_atlassian"
    assert config.exp_id == "10"
    assert config.what_changed == "CNN trained without atlassian"
    assert config.seed == 7
    assert run_seed(Path("20261202-122728-nn_v2_cnn-s2026")) == 2026
    log = tmp_path / "log.csv"
    pd.DataFrame(
        {
            "exp_id": ["5", "5", "5", "6"],
            "run_id": ["a", "a", "b", "c"],
            "split": ["val", "test", "val", "val"],
        }
    ).to_csv(log, index=False)
    assert reference_run_ids(log) == ["a", "b"]
