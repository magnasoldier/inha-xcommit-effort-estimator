from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

MIN_HOURS = 0.25
MAX_HOURS = 80.0
ISSUE_TYPES = ("Bug", "Feature", "Improvement", "Task")
PRIORITIES = ("Critical", "High", "Medium", "Low")
SOURCES = ("mariadb", "atlassian", "apache", "unknown")


def text_of(df: pd.DataFrame) -> list[str]:
    titles = df["title"].fillna("").astype(str)
    descriptions = df["description"].fillna("").astype(str)
    return (titles + "\n" + descriptions).tolist()


def to_target(hours: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(hours, dtype=np.float64))


def from_target(target: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.asarray(target, dtype=np.float64)), MIN_HOURS, MAX_HOURS)


def _one_hot(values: pd.Series, categories: tuple[str, ...], fallback: str | None = None) -> np.ndarray:
    encoded = np.zeros((len(values), len(categories)), dtype=np.float64)
    index = {name: position for position, name in enumerate(categories)}
    for row, value in enumerate(values):
        position = index.get(value)
        if position is None and fallback is not None:
            position = index[fallback]
        if position is not None:
            encoded[row, position] = 1.0
    return encoded


def _log_word_count(texts: pd.Series) -> np.ndarray:
    counts = texts.fillna("").astype(str).str.split().str.len()
    return np.log1p(counts.to_numpy(dtype=np.float64))


def metadata_frame(df: pd.DataFrame) -> np.ndarray:
    return np.hstack(
        [
            _one_hot(df["issue_type"], ISSUE_TYPES),
            _one_hot(df["priority"], PRIORITIES),
            _one_hot(df["source"], SOURCES, fallback="unknown"),
            _log_word_count(df["title"])[:, None],
            _log_word_count(df["description"])[:, None],
        ]
    )


def grid_search(
    factory: Callable[[dict], Any],
    grid: dict[str, list],
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> tuple[dict, list[dict]]:
    keys = list(grid)
    results: list[dict] = []
    for values in itertools.product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values, strict=True))
        model = factory(params).fit(train)
        predicted = model.predict(val).hours
        val_mae = float(np.mean(np.abs(predicted - val["hours"].to_numpy(dtype=np.float64))))
        results.append({"params": params, "val_mae": val_mae})
    best = min(results, key=lambda result: result["val_mae"])
    return best["params"], results
