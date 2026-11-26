import csv
from pathlib import Path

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
from ml.baselines.median import MedianBaseline
from ml.baselines.tfidf_lgbm import TfidfLgbmBaseline
from ml.baselines.tfidf_ridge import TfidfRidgeBaseline
from ml.evaluate import main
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


def split_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    full = make_frame(250, seed=0)
    return full.iloc[:200].reset_index(drop=True), full.iloc[200:].reset_index(drop=True)


def mae(model: object, df: pd.DataFrame) -> float:
    return float(np.mean(np.abs(model.predict(df).hours - df["hours"].to_numpy())))


def test_ridge_beats_median() -> None:
    train, val = split_frame()
    assert mae(TfidfRidgeBaseline(min_df=1).fit(train), val) < mae(MedianBaseline().fit(train), val)


def test_ridge_predictions_within_bounds() -> None:
    train, val = split_frame()
    hours = TfidfRidgeBaseline(min_df=1).fit(train).predict(val).hours
    assert hours.min() >= MIN_HOURS
    assert hours.max() <= MAX_HOURS


def test_ridge_deterministic() -> None:
    train, val = split_frame()
    first = TfidfRidgeBaseline(min_df=1, seed=3).fit(train).predict(val).hours
    second = TfidfRidgeBaseline(min_df=1, seed=3).fit(train).predict(val).hours
    assert np.array_equal(first, second)


def test_ridge_params_counts_coefficients() -> None:
    train, _ = split_frame()
    model = TfidfRidgeBaseline(min_df=1).fit(train)
    assert model.params == len(model.pipeline.named_steps["tfidf"].vocabulary_) + 1


def lgbm(**overrides: object) -> TfidfLgbmBaseline:
    settings: dict = {"n_estimators": 50, "svd_dim": 20, "min_df": 1}
    settings.update(overrides)
    return TfidfLgbmBaseline(**settings)


def test_lgbm_beats_median() -> None:
    train, val = split_frame()
    assert mae(lgbm().fit(train), val) < mae(MedianBaseline().fit(train), val)


def test_lgbm_deterministic() -> None:
    train, val = split_frame()
    first = lgbm(seed=5).fit(train).predict(val).hours
    second = lgbm(seed=5).fit(train).predict(val).hours
    assert np.array_equal(first, second)


def test_lgbm_predictions_within_bounds() -> None:
    train, val = split_frame()
    hours = lgbm().fit(train).predict(val).hours
    assert hours.min() >= MIN_HOURS
    assert hours.max() <= MAX_HOURS


def test_lgbm_handles_vocabulary_smaller_than_svd_dim() -> None:
    train, val = split_frame()
    model = lgbm(svd_dim=500).fit(train)
    assert model.svd is not None
    assert model.svd.n_components < 500
    assert len(model.predict(val).hours) == len(val)
    assert model.params > 0


def write_splits(root: Path, *, with_test: bool = False) -> Path:
    folder = root / "data" / "processed" / "v2"
    folder.mkdir(parents=True)
    full = make_frame(300, seed=1)
    full.iloc[:200].to_parquet(folder / "train.parquet")
    full.iloc[200:250].to_parquet(folder / "val.parquet")
    if with_test:
        full.iloc[250:].to_parquet(folder / "test.parquet")
    return root / "data"


def test_main_tfidf_ridge_appends_one_row(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = write_splits(tmp_path)
    log = tmp_path / "log.csv"
    code = main(["--baseline", "tfidf_ridge", "--data-dir", str(data_dir), "--log", str(log)])
    assert code == 0
    assert capsys.readouterr().out.count("grid ") == 4
    with log.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["exp_id"] == "2"
    assert rows[0]["model"] == "tfidf_ridge"
    assert rows[0]["split"] == "val"


def test_main_tfidf_ridge_test_needs_final(tmp_path: Path) -> None:
    data_dir = write_splits(tmp_path, with_test=True)
    args = ["--baseline", "tfidf_ridge", "--data-dir", str(data_dir), "--log", str(tmp_path / "log.csv")]
    with pytest.raises(PermissionError):
        main([*args, "--split", "test"])
    assert main([*args, "--final"]) == 0
