import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.conformal import MAX_HOURS, MIN_HOURS, interval
from ml.data import EffortDataset, collate, encode_texts
from ml.models.registry import build_model
from ml.predictions import Predictions
from xcommit_core.features import metadata_matrix
from xcommit_core.scaler import Scaler
from xcommit_core.version import PREPROCESS_VERSION
from xcommit_core.vocab import Vocab

TARGETS = ("hours", "log1p_hours")
PREDICT_BATCH_SIZE = 256
SERVING_SOURCE = "unknown"


class NNPredictor:
    def __init__(
        self,
        model: torch.nn.Module,
        vocab: Vocab,
        scaler: Scaler,
        calibration: dict | None,
        target: str,
    ) -> None:
        if target not in TARGETS:
            raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
        self.model = model
        self.vocab = vocab
        self.scaler = scaler
        self.calibration = calibration
        self.target = target

    def encode(self, df: pd.DataFrame) -> tuple[list[list[int]], list[list[int]], np.ndarray]:
        titles = df["title"].tolist()
        descriptions = df["description"].tolist()
        title_ids, desc_ids = encode_texts(self.vocab, titles, descriptions)
        metadata = metadata_matrix(
            titles,
            descriptions,
            df["issue_type"].tolist(),
            df["priority"].tolist(),
            [SERVING_SOURCE] * len(df),
            self.scaler,
        )
        return title_ids, desc_ids, metadata

    def predict_hours(self, df: pd.DataFrame) -> np.ndarray:
        title_ids, desc_ids, metadata = self.encode(df)
        dataset = EffortDataset(title_ids, desc_ids, metadata)
        device = next(self.model.parameters()).device
        outputs: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(dataset), PREDICT_BATCH_SIZE):
                stop = min(start + PREDICT_BATCH_SIZE, len(dataset))
                batch = collate([dataset[index] for index in range(start, stop)])
                batch = {key: value.to(device) for key, value in batch.items()}
                outputs.append(self.model(**batch).cpu().numpy().astype(np.float64))
        raw = np.concatenate(outputs) if outputs else np.zeros(0)
        hours = np.expm1(raw) if self.target == "log1p_hours" else raw
        return np.clip(hours, MIN_HOURS, MAX_HOURS)

    def predict(self, df: pd.DataFrame) -> Predictions:
        hours = self.predict_hours(df)
        if self.calibration is None:
            return Predictions(hours=hours)
        low, high = interval(hours, self.calibration)
        return Predictions(hours=hours, low=low, high=high)


def load_run(run_dir: Path) -> NNPredictor:
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    if config["preprocess_version"] != PREPROCESS_VERSION:
        raise ValueError(
            f"run was built with preprocess_version {config['preprocess_version']}, "
            f"current code is {PREPROCESS_VERSION}"
        )
    model = build_model(config["model"], config["arch"])
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True, map_location="cpu"))
    model.eval()
    return NNPredictor(
        model=model,
        vocab=Vocab.load(run_dir / "vocab.json"),
        scaler=Scaler.load(run_dir / "metadata_scaler.json"),
        calibration=config.get("conformal"),
        target=config["target"],
    )
