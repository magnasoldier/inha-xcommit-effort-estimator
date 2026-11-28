import numpy as np
import pytest

from ml.conformal import MAX_HOURS, MIN_HOURS, calibrate, conformal_quantile, interval


def test_quantile_uses_finite_sample_rank():
    residuals = np.arange(1, 11, dtype=float)
    assert conformal_quantile(residuals, 0.8) == 9.0


def test_quantile_rank_above_n_returns_max():
    residuals = np.array([0.3, 0.1, 0.2])
    assert conformal_quantile(residuals, 0.8) == 0.3


def test_quantile_empty_raises():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]))


def synthetic(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pred = np.exp(rng.uniform(np.log(0.5), np.log(40), count))
    y = np.expm1(np.log1p(pred) + rng.normal(0, 0.5, count)).clip(min=0.0)
    return y, pred


def test_small_tier_falls_back_to_global():
    y, pred = synthetic(400, 0)
    pred = np.minimum(pred, 20.0)
    pred[:10] = 60.0
    calibration = calibrate(y, pred)
    assert calibration["per_tier"]["XL"] is None
    assert calibration["per_tier_n"]["XL"] < 50
    low, _ = interval(np.array([60.0]), calibration)
    expected_low = np.expm1(np.log1p(60.0) - calibration["global_q"])
    assert low[0] == pytest.approx(min(max(expected_low, MIN_HOURS), MAX_HOURS))


def test_coverage_on_fresh_rows():
    y, pred = synthetic(2000, 1)
    calibration = calibrate(y, pred)
    fresh_y, fresh_pred = synthetic(4000, 2)
    low, high = interval(fresh_pred, calibration)
    covered = np.mean((fresh_y >= low) & (fresh_y <= high))
    assert 0.75 <= covered <= 0.85


def test_interval_is_clipped():
    calibration = {"level": 0.8, "global_q": 3.0, "per_tier": {}, "per_tier_n": {}}
    low, high = interval(np.array([0.25, 80.0]), calibration)
    assert np.all(low >= MIN_HOURS)
    assert np.all(high <= MAX_HOURS)
    assert low[0] == MIN_HOURS
    assert high[1] == MAX_HOURS
