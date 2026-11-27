import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_STD = 1e-8


@dataclass
class Scaler:
    names: list[str]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, matrix: np.ndarray, names: list[str]) -> "Scaler":
        if matrix.ndim != 2:
            raise ValueError("matrix must be 2-D")
        if matrix.shape[0] == 0:
            raise ValueError("matrix has no rows")
        if matrix.shape[1] != len(names):
            raise ValueError("column count does not match names")
        std = matrix.std(axis=0, ddof=0)
        std = np.where(std < MIN_STD, 1.0, std)
        return cls(names=list(names), mean=matrix.mean(axis=0).tolist(), std=std.tolist())

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        array = np.asarray(matrix, dtype=np.float64)
        if array.ndim not in (1, 2):
            raise ValueError("matrix must be 1-D or 2-D")
        if array.shape[-1] != len(self.names):
            raise ValueError("wrong number of columns")
        scaled = (array - np.asarray(self.mean)) / np.asarray(self.std)
        return scaled.astype(np.float32)

    def to_dict(self) -> dict[str, list]:
        return {"names": list(self.names), "mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, data: dict) -> "Scaler":
        names, mean, std = list(data["names"]), list(data["mean"]), list(data["std"])
        if not len(names) == len(mean) == len(std):
            raise ValueError("names, mean and std must have equal length")
        if any(value <= 0 for value in std):
            raise ValueError("std values must be positive")
        return cls(names=names, mean=[float(v) for v in mean], std=[float(v) for v in std])

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Scaler":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
