import csv
import math
from pathlib import Path

import pandas as pd
import pytest

from ml.evaluate import LOG_COLUMNS, append_to_log, config_hash, load_split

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
