import numpy as np
import pandas as pd

from ml.error_analysis import (
    aggregate_seeds,
    attach_predictions,
    confusion_matrix,
    group_metrics,
    length_bucket,
    worst_cases,
)


def toy_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "issue_id": ["a", "b", "c", "d"],
            "source": ["x", "x", "y", "y"],
            "hours": [1.0, 10.0, 4.0, 30.0],
        }
    )
    hours = np.array([3.0, 6.0, 4.0, 10.0])
    return attach_predictions(frame, hours, hours - 1.0, hours + 1.0)


def test_group_metrics_on_toy_frame():
    table = group_metrics(toy_frame(), "source")
    assert table["x"]["n"] == 2
    assert table["x"]["mae_h"] == 3.0
    assert table["x"]["mdae_h"] == 3.0
    assert table["y"]["mae_h"] == 10.0
    assert table["x"]["coverage80"] == 0.0
    assert table["x"]["width80"] == 2.0
    assert table["y"]["coverage80"] == 0.5


def test_length_bucket_edges():
    assert [length_bucket(n) for n in (0, 20, 21, 100, 101, 300, 301)] == [
        "0-20",
        "0-20",
        "21-100",
        "21-100",
        "101-300",
        "101-300",
        ">300",
    ]


def test_signed_error_sign():
    table = group_metrics(toy_frame(), "source")
    assert table["x"]["bias_h"] == -1.0
    assert table["y"]["bias_h"] == -10.0
    over = group_metrics(toy_frame().iloc[[0]], "source")
    assert over["x"]["bias_h"] == 2.0


def test_worst_cases_ordering():
    worst = worst_cases(toy_frame(), 2)
    assert worst["issue_id"].tolist() == ["d", "b"]


def test_confusion_matrix_counts():
    counts = confusion_matrix(toy_frame())
    assert sum(sum(row) for row in counts) == 4
    assert counts[0][1] == 1


def test_aggregate_seeds_mean_and_std():
    first = {"g": {"n": 2.0, "mae_h": 1.0, "mdae_h": 1.0, "bias_h": 0.0, "coverage80": 0.5, "width80": 1.0}}
    second = {"g": {"n": 2.0, "mae_h": 3.0, "mdae_h": 1.0, "bias_h": 0.0, "coverage80": 0.5, "width80": 1.0}}
    merged = aggregate_seeds([first, second])
    assert merged["g"]["mae_h"] == {"mean": 2.0, "std": 1.0}
