import time
from pathlib import Path

import pandas as pd

from backend.artifacts import REDOWNLOAD_HINT, ArtifactError, load_model_config, verify_manifest
from backend.schemas import PredictRequest, PredictResponse
from backend.signals import extract_signals
from backend.warnings import confidence_warning
from ml.nn_predictor import NNPredictor, load_run
from xcommit_core.tiers import tier_from_hours
from xcommit_core.tokenizer import preprocess


class ModelPredictor:
    model_loaded = True

    def __init__(self, nn: NNPredictor, model_config: dict, model_version: str) -> None:
        self.nn = nn
        self.model_config = model_config
        self.model_version = model_version

    @classmethod
    def from_dir(cls, artifact_dir: Path) -> "ModelPredictor":
        artifact_dir = Path(artifact_dir)
        tag = verify_manifest(artifact_dir)
        config = load_model_config(artifact_dir)
        try:
            nn = load_run(artifact_dir)
        except Exception as error:
            raise ArtifactError(
                f"model.pt could not be loaded ({type(error).__name__}); {REDOWNLOAD_HINT}"
            ) from error
        return cls(nn, config, tag or config["run_id"])

    def predict(self, request: PredictRequest) -> PredictResponse:
        frame = pd.DataFrame(
            [
                {
                    "title": request.title,
                    "description": request.description,
                    "issue_type": request.issue_type,
                    "priority": request.priority,
                }
            ]
        )
        start = time.perf_counter()
        predictions = self.nn.predict(frame)
        inference_ms = (time.perf_counter() - start) * 1000
        hours = float(predictions.hours[0])
        tokens = preprocess(request.title + "\n" + request.description)
        oov_ratio = round(self.nn.vocab.oov_ratio(tokens), 3)
        return PredictResponse(
            predicted_hours=round(hours, 2),
            range_low=round(float(predictions.low[0]), 2),
            range_high=round(float(predictions.high[0]), 2),
            interval_level=self.model_config["conformal"]["level"],
            effort_tier=tier_from_hours(hours),
            oov_ratio=oov_ratio,
            confidence_warning=confidence_warning(len(tokens), request.description, oov_ratio),
            extracted_signals=extract_signals(request.title, request.description),
            model_version=self.model_version,
            inference_ms=round(inference_ms, 3),
        )
