import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.examples import EXAMPLES
from backend.schemas import ExamplesResponse, HealthResponse, PredictRequest, PredictResponse
from backend.stub_predictor import StubPredictor

DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(predictor: StubPredictor | None = None) -> FastAPI:
    app = FastAPI(title="xCommit API", version="0.1.0")
    app.state.predictor = predictor or StubPredictor()

    if os.environ.get("XCOMMIT_DEV_CORS") == "1":
        app.add_middleware(
            CORSMiddleware,
            allow_origins=DEV_ORIGINS,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        current = app.state.predictor
        return HealthResponse(
            status="ok",
            model_loaded=current.model_loaded,
            model_version=current.model_version,
        )

    @app.get("/api/examples", response_model=ExamplesResponse)
    def examples() -> ExamplesResponse:
        return ExamplesResponse(examples=EXAMPLES)

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        return app.state.predictor.predict(request)

    return app


app = create_app()
