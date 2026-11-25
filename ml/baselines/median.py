from __future__ import annotations

import numpy as np
import pandas as pd

from ml.predictions import Predictions


class MedianBaseline:
    params = 1

    def __init__(self) -> None:
        self.median_hours = 0.0

    def fit(self, df: pd.DataFrame) -> MedianBaseline:
        self.median_hours = float(df["hours"].median())
        return self

    def predict(self, df: pd.DataFrame) -> Predictions:
        return Predictions(hours=np.full(len(df), self.median_hours))
