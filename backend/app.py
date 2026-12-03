from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.artifacts import ArtifactError
from backend.examples import EXAMPLES
from backend.model_info import DEFAULT_EXPERIMENTS_PATH, REPO_ROOT, build_model_info, load_experiments
from backend.schemas import (
    ExamplesResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from backend.stub_predictor import StubPredictor

if TYPE_CHECKING:
    from backend.predictor import ModelPredictor

DEFAULT_ARTIFACT_DIR = "artifacts/release"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(
    predictor: StubPredictor | ModelPredictor | None = None,
    experiments_path: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="xCommit API", version="0.1.0")
    app.state.predictor = predictor or StubPredictor()
    experiments = load_experiments(experiments_path or DEFAULT_EXPERIMENTS_PATH)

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

    @app.get("/api/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        return build_model_info(app.state.predictor, experiments)

    return app


app = create_app()


def create_demo_app() -> FastAPI:
    from backend.predictor import ModelPredictor

    artifact_dir = Path(os.environ.get("XCOMMIT_ARTIFACT_DIR") or DEFAULT_ARTIFACT_DIR)
    app = create_app(ModelPredictor.from_dir(artifact_dir))
    if (FRONTEND_DIST / "index.html").exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
    return app


def create_demo_app_or_exit() -> FastAPI:
    try:
        return create_demo_app()
    except ArtifactError as error:
        raise SystemExit(f"error: {error}") from error
