import time

from backend.schemas import PredictRequest, PredictResponse
from backend.signals import confidence_warning, extract_signals


class StubPredictor:
    model_version = "stub-0"
    model_loaded = True

    def predict(self, request: PredictRequest) -> PredictResponse:
        start = time.perf_counter()
        return PredictResponse(
            predicted_hours=2.0,
            range_low=0.75,
            range_high=6.0,
            interval_level=0.8,
            effort_tier="S",
            oov_ratio=0.0,
            confidence_warning=confidence_warning(request.title, request.description),
            extracted_signals=extract_signals(request.description),
            model_version=self.model_version,
            inference_ms=round((time.perf_counter() - start) * 1000, 3),
        )
