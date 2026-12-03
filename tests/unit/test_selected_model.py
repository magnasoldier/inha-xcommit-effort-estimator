import csv
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[2] / "experiments" / "experiment_log.csv"


def selected_rows() -> list[dict[str, str]]:
    with LOG_PATH.open(newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["selected"] == "True"]


def test_exactly_one_run_is_selected() -> None:
    assert len({row["run_id"] for row in selected_rows()}) == 1


def test_selected_run_has_val_and_test_rows() -> None:
    splits = sorted(row["split"] for row in selected_rows())
    assert splits == ["test", "val"]


def test_selected_run_is_the_cnn() -> None:
    assert {row["model"] for row in selected_rows()} == {"nn_v2_cnn"}
