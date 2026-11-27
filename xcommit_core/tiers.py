from bisect import bisect_right

import numpy as np

TIERS = ("XS", "S", "M", "L", "XL")
TIER_EDGES_HOURS = (2.0, 4.0, 8.0, 24.0)


def tier_from_hours(hours: float) -> str:
    return TIERS[bisect_right(TIER_EDGES_HOURS, hours)]


def tiers_from_hours(hours: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(np.asarray(TIER_EDGES_HOURS), np.asarray(hours), side="right")
    return np.asarray(TIERS)[indices]
