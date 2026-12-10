"""FastAPI app.

Run locally:
    MODEL_PATH=models/bottle/export/weights/torch/model.pt \
        uv run uvicorn inspection.service.app:app --port 8000
Then:
    curl localhost:8000/health
    curl -F file=@data/mvtec_ad/bottle/test/broken_large/000.png localhost:8000/predict
"""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Protocol

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from inspection.service.predictor import PredictionResult, Predictor

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("inspection.service")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB: a guard against huge uploads, not a real limit


class SupportsPredict(Protocol):
    def predict(self, image: Image.Image) -> PredictionResult: ...


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_file: str | None


class PredictResponse(BaseModel):
    filename: str | None
    anomaly_score: float
    is_anomalous: bool
    threshold: float
    heatmap_png_base64: str
    inference_ms: float


def create_app(predictor: SupportsPredict | None = None) -> FastAPI:
    """Build the app. Tests pass a predictor in; in production it is loaded from MODEL_PATH."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model once at start-up, not per request (loading takes seconds).
        app.state.predictor = predictor
        app.state.model_file = None
        if predictor is None:
            model_path = os.getenv("MODEL_PATH")
            if model_path and Path(model_path).exists():
                app.state.predictor = Predictor(Path(model_path))
                app.state.model_file = model_path
                log.info("model loaded from %s", model_path)
            else:
                log.warning("no model loaded: MODEL_PATH=%r does not exist", model_path)
        yield

    app = FastAPI(title="Visual Quality Inspection Service", version="0.1.0", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=request.app.state.predictor is not None,
            model_file=request.app.state.model_file,
        )

    @app.post("/predict", response_model=PredictResponse)
    async def predict(request: Request, file: Annotated[UploadFile, File()]) -> PredictResponse:
        model: SupportsPredict | None = request.app.state.predictor
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")

        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file larger than 10 MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError) as err:
            raise HTTPException(status_code=400, detail="file is not a readable image") from err

        result = model.predict(image)
        log.info(
            "predict %s score=%.3f ms=%.1f",
            file.filename,
            result.anomaly_score,
            result.inference_ms,
        )
        return PredictResponse(
            filename=file.filename,
            anomaly_score=result.anomaly_score,
            is_anomalous=result.is_anomalous,
            threshold=Predictor.THRESHOLD,
            heatmap_png_base64=result.heatmap_png_base64,
            inference_ms=result.inference_ms,
        )

    return app


app = create_app()
