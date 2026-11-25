from __future__ import annotations

import numpy as np

TIERS = ("XS", "S", "M", "L", "XL")
TIER_EDGES_HOURS = (2.0, 4.0, 8.0, 24.0)


def tier_from_hours(hours: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(np.asarray(TIER_EDGES_HOURS), np.asarray(hours, dtype=float), side="right")
    return np.asarray(TIERS)[indices]


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def mdae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.median(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    diff = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    return float(np.sqrt(np.mean(diff**2)))


def mae_log(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.log1p(np.asarray(y, dtype=float)) - np.log1p(np.asarray(p, dtype=float)))))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    return ranks


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    ry = _average_ranks(y)
    rp = _average_ranks(p)
    if np.all(ry == ry[0]) or np.all(rp == rp[0]):
        return float("nan")
    return float(np.corrcoef(ry, rp)[0, 1])


def tier_macro_f1(t_true: np.ndarray, t_pred: np.ndarray) -> float:
    t_true = np.asarray(t_true)
    t_pred = np.asarray(t_pred)
    labels = sorted(set(t_true.tolist()) | set(t_pred.tolist()))
    scores = []
    for label in labels:
        true_pos = float(np.sum((t_true == label) & (t_pred == label)))
        predicted = float(np.sum(t_pred == label))
        actual = float(np.sum(t_true == label))
        precision = true_pos / predicted if predicted else 0.0
        recall = true_pos / actual if actual else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def tier_accuracy(t_true: np.ndarray, t_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(t_true) == np.asarray(t_pred)))


def interval_coverage(y: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(low, dtype=float) <= y) & (y <= np.asarray(high, dtype=float))))


def interval_width(low: np.ndarray, high: np.ndarray) -> float:
    return float(np.mean(np.asarray(high, dtype=float) - np.asarray(low, dtype=float)))


def _validated(name: str, values: np.ndarray, length: int | None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} has length {len(array)}, expected {length}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nan or inf")
    if np.any(array < 0):
        raise ValueError(f"{name} contains negative values")
    return array


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    if y.size == 0:
        raise ValueError("empty input")
    y = _validated("y_true", y, None)
    p = _validated("y_pred", y_pred, len(y))
    metrics = {
        "mae_h": mae(y, p),
        "mdae_h": mdae(y, p),
        "rmse_h": rmse(y, p),
        "mae_log": mae_log(y, p),
        "spearman": spearman(y, p),
        "tier_f1": tier_macro_f1(tier_from_hours(y), tier_from_hours(p)),
        "tier_acc": tier_accuracy(tier_from_hours(y), tier_from_hours(p)),
        "coverage80": float("nan"),
        "width80": float("nan"),
    }
    if low is not None and high is not None:
        lo = _validated("low", low, len(y))
        hi = _validated("high", high, len(y))
        metrics["coverage80"] = interval_coverage(y, lo, hi)
        metrics["width80"] = interval_width(lo, hi)
    return metrics
