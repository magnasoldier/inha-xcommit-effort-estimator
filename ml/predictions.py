from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass
class Predictions:
    hours: np.ndarray
    low: np.ndarray | None = None
    high: np.ndarray | None = None


class Predictor(Protocol):
    def predict(self, df: pd.DataFrame) -> Predictions: ...
