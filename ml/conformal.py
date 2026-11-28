import math

import numpy as np

from xcommit_core.tiers import TIERS, tiers_from_hours

CONFORMAL_LEVEL = 0.8
MIN_TIER_ROWS = 50
MIN_HOURS = 0.25
MAX_HOURS = 80.0


def conformal_quantile(residuals: np.ndarray, level: float = CONFORMAL_LEVEL) -> float:
    values = np.asarray(residuals, dtype=float)
    count = len(values)
    if count == 0:
        raise ValueError("residuals are empty")
    rank = math.ceil((count + 1) * level)
    if rank > count:
        return float(values.max())
    return float(np.sort(values)[rank - 1])


def calibrate(y_hours: np.ndarray, pred_hours: np.ndarray) -> dict:
    y = np.asarray(y_hours, dtype=float)
    pred = np.asarray(pred_hours, dtype=float)
    residuals = np.abs(np.log1p(y) - np.log1p(pred))
    predicted_tiers = tiers_from_hours(pred)
    per_tier: dict[str, float | None] = {}
    per_tier_n: dict[str, int] = {}
    for tier in TIERS:
        selected = residuals[predicted_tiers == tier]
        per_tier_n[tier] = int(len(selected))
        per_tier[tier] = conformal_quantile(selected) if len(selected) >= MIN_TIER_ROWS else None
    return {
        "level": CONFORMAL_LEVEL,
        "global_q": conformal_quantile(residuals),
        "per_tier": per_tier,
        "per_tier_n": per_tier_n,
    }


def tier_quantile(tier: str, calibration: dict) -> float:
    value = calibration["per_tier"].get(tier)
    return float(calibration["global_q"] if value is None else value)


def interval(pred_hours: np.ndarray, calibration: dict) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred_hours, dtype=float)
    quantiles = np.array([tier_quantile(str(tier), calibration) for tier in tiers_from_hours(pred)])
    center = np.log1p(pred)
    low = np.clip(np.expm1(center - quantiles), MIN_HOURS, MAX_HOURS)
    high = np.clip(np.expm1(center + quantiles), MIN_HOURS, MAX_HOURS)
    return low, high
