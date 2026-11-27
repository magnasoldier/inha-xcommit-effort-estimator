from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.baselines.common import from_target, metadata_frame, text_of, to_target
from ml.predictions import Predictions
from xcommit_core.tokenizer import preprocess

LGBM_GRID = {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1]}


def preprocess_bigrams(text: str) -> list[str]:
    tokens = preprocess(text)
    bigrams = [f"{left} {right}" for left, right in zip(tokens, tokens[1:], strict=False)]
    return tokens + bigrams


class TfidfLgbmBaseline:
    def __init__(
        self,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        n_estimators: int = 500,
        svd_dim: int = 300,
        max_features: int = 50000,
        min_df: int = 2,
        seed: int = 42,
    ) -> None:
        self.svd_dim = svd_dim
        self.seed = seed
        self.vectorizer = TfidfVectorizer(
            analyzer=preprocess_bigrams, min_df=min_df, max_features=max_features, sublinear_tf=True
        )
        self.svd: TruncatedSVD | None = None
        self.regressor = LGBMRegressor(
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    def _features(self, df: pd.DataFrame, svd_part: np.ndarray) -> np.ndarray:
        return np.hstack([svd_part, metadata_frame(df)])

    def fit(self, df: pd.DataFrame) -> TfidfLgbmBaseline:
        tfidf = self.vectorizer.fit_transform(text_of(df))
        components = max(1, min(self.svd_dim, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=components, random_state=self.seed)
        reduced = self.svd.fit_transform(tfidf)
        self.regressor.fit(self._features(df, reduced), to_target(df["hours"].to_numpy()))
        return self

    def predict(self, df: pd.DataFrame) -> Predictions:
        assert self.svd is not None
        reduced = self.svd.transform(self.vectorizer.transform(text_of(df)))
        return Predictions(hours=from_target(self.regressor.predict(self._features(df, reduced))))

    @property
    def params(self) -> int:
        assert self.svd is not None
        nodes = self.regressor.booster_.trees_to_dataframe()
        total_leaves = int(nodes["split_feature"].isna().sum())
        return int(self.svd.components_.size + total_leaves)
