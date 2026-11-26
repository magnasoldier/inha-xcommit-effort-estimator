from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from ml.baselines.common import from_target, text_of, to_target
from ml.predictions import Predictions

RIDGE_GRID = {"alpha": [0.3, 1.0, 3.0, 10.0]}


class TfidfRidgeBaseline:
    def __init__(
        self, alpha: float = 1.0, max_features: int = 50000, min_df: int = 2, seed: int = 42
    ) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=min_df,
                        max_features=max_features,
                        sublinear_tf=True,
                    ),
                ),
                ("ridge", Ridge(alpha=alpha, random_state=seed)),
            ]
        )

    def fit(self, df: pd.DataFrame) -> TfidfRidgeBaseline:
        self.pipeline.fit(text_of(df), to_target(df["hours"].to_numpy()))
        return self

    def predict(self, df: pd.DataFrame) -> Predictions:
        return Predictions(hours=from_target(self.pipeline.predict(text_of(df))))

    @property
    def params(self) -> int:
        return int(self.pipeline.named_steps["ridge"].coef_.size + 1)
