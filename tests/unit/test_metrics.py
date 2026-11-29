import math

import numpy as np
import pytest

from ml.metrics import (
    compute_metrics,
    interval_coverage,
    interval_width,
    mae,
    mae_log,
    mdae,
    rmse,
    spearman,
    tier_accuracy,
    tier_macro_f1,
)
from xcommit_core.tiers import tiers_from_hours


def test_regression_metrics() -> None:
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    assert mdae([1, 2, 3], [1, 2, 5]) == 0.0
    assert rmse([1, 2, 3], [1, 2, 5]) == pytest.approx(math.sqrt(4 / 3))
    assert mae_log([1], [3]) == pytest.approx(math.log(4) - math.log(2))


def test_spearman() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)
    assert math.isnan(spearman([1, 2, 3], [5, 5, 5]))


def test_tiers_from_hours() -> None:
    result = tiers_from_hours(np.array([0.25, 1.99, 2, 3.99, 4, 8, 23.9, 24, 80]))
    assert result.tolist() == ["XS", "XS", "S", "S", "M", "L", "L", "XL", "XL"]


def test_tier_scores() -> None:
    t_true = ["XS", "XS", "S"]
    t_pred = ["XS", "S", "S"]
    assert tier_macro_f1(t_true, t_pred) == pytest.approx(2 / 3)
    assert tier_macro_f1(t_true, t_true) == 1.0
    assert tier_accuracy(t_true, t_pred) == pytest.approx(2 / 3)


def test_interval_metrics() -> None:
    low, high = [0.5, 6, 9], [2, 8, 11]
    assert interval_coverage([1, 5, 10], low, high) == pytest.approx(2 / 3)
    assert interval_width(low, high) == pytest.approx(5.5 / 3)


def test_compute_metrics_keys_and_missing_interval() -> None:
    result = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert set(result) == {
        "mae_h",
        "mdae_h",
        "rmse_h",
        "mae_log",
        "spearman",
        "tier_f1",
        "tier_acc",
        "coverage80",
        "width80",
    }
    assert math.isnan(result["coverage80"])
    assert math.isnan(result["width80"])


def test_compute_metrics_with_interval() -> None:
    result = compute_metrics(
        np.array([1.0, 5.0, 10.0]),
        np.array([1.0, 5.0, 10.0]),
        np.array([0.5, 6.0, 9.0]),
        np.array([2.0, 8.0, 11.0]),
    )
    assert result["coverage80"] == pytest.approx(2 / 3)
    assert result["width80"] == pytest.approx(5.5 / 3)


@pytest.mark.parametrize(
    ("y", "p"),
    [
        ([1.0, 2.0], [1.0]),
        ([], []),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, float("inf")]),
        ([1.0, -2.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, -2.0]),
    ],
)
def test_compute_metrics_rejects_bad_input(y: list[float], p: list[float]) -> None:
    with pytest.raises(ValueError):
        compute_metrics(np.array(y), np.array(p))


def test_compute_metrics_rejects_bad_interval() -> None:
    y = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        compute_metrics(y, y, np.array([-1.0, 0.0]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError):
        compute_metrics(y, y, np.array([0.0]), np.array([2.0, 3.0]))
