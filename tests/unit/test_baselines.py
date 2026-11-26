import numpy as np
import pandas as pd
import pytest

from ml.baselines.common import (
    MAX_HOURS,
    MIN_HOURS,
    from_target,
    grid_search,
    metadata_frame,
    text_of,
    to_target,
)
from ml.predictions import Predictions

FILLER = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "kappa", "sigma", "omega"]


def make_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    descriptions = []
    hours = []
    for _ in range(n):
        words = list(rng.choice(FILLER, size=int(rng.integers(5, 15))))
        roll = rng.random()
        if roll < 0.3:
            words.extend(["refactor", "migration"])
            hours.append(rng.uniform(20, 40))
        elif roll < 0.6:
            words.append("typo")
            hours.append(rng.uniform(0.5, 1.0))
        else:
            hours.append(rng.uniform(2, 6))
        rng.shuffle(words)
        descriptions.append(" ".join(words))
    return pd.DataFrame(
        {
            "title": [f"task {i}" for i in range(n)],
            "description": descriptions,
            "issue_type": rng.choice(["Bug", "Feature", "Improvement", "Task"], size=n),
            "priority": rng.choice(["Critical", "High", "Medium", "Low"], size=n),
            "source": rng.choice(["mariadb", "atlassian", "apache"], size=n),
            "hours": hours,
        }
    )


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_frame()


def test_target_round_trip() -> None:
    hours = np.array([0.5, 3.0, 40.0])
    assert from_target(to_target(hours)) == pytest.approx(hours)


def test_from_target_clips() -> None:
    result = from_target(to_target(np.array([0.0, 1000.0])))
    assert result[0] == MIN_HOURS
    assert result[1] == MAX_HOURS


def test_text_of_joins_title_and_description(frame: pd.DataFrame) -> None:
    assert text_of(frame.head(1)) == [f"task 0\n{frame['description'].iloc[0]}"]


def test_metadata_shape_and_one_hot(frame: pd.DataFrame) -> None:
    meta = metadata_frame(frame)
    assert meta.shape == (len(frame), 14)
    assert np.all(meta[:, :12].sum(axis=1) == 3)


def test_unknown_source_uses_unknown_slot(frame: pd.DataFrame) -> None:
    odd = frame.head(2).copy()
    odd["source"] = ["jira-cloud", "unknown"]
    meta = metadata_frame(odd)
    assert meta[0, 8:12].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert meta[1, 8:12].tolist() == [0.0, 0.0, 0.0, 1.0]


class FakeModel:
    def __init__(self, offset: float) -> None:
        self.offset = offset

    def fit(self, df: pd.DataFrame) -> "FakeModel":
        return self

    def predict(self, df: pd.DataFrame) -> Predictions:
        return Predictions(hours=np.full(len(df), self.offset))


def test_grid_search_picks_lowest_val_mae(frame: pd.DataFrame) -> None:
    val = frame.head(10).assign(hours=5.0)
    best, results = grid_search(
        lambda params: FakeModel(params["offset"] + params["shift"]),
        {"offset": [1.0, 5.0, 9.0], "shift": [0.0, 1.0]},
        frame,
        val,
    )
    assert best == {"offset": 5.0, "shift": 0.0}
    assert len(results) == 6
    assert results[0]["params"] == {"offset": 1.0, "shift": 0.0}


def test_grid_search_tie_takes_first(frame: pd.DataFrame) -> None:
    val = frame.head(10).assign(hours=5.0)
    best, _ = grid_search(lambda params: FakeModel(params["offset"]), {"offset": [4.0, 6.0]}, frame, val)
    assert best == {"offset": 4.0}
