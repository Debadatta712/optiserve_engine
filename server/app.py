import asyncio
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from engines import DistilBertEngine, YoloEngine

from .batcher import DynamicBatcher
from .schemas import (
    HealthResponse,
    SentimentRequest,
    SentimentResponse,
    YoloResponse,
)


async def _warmup_batchers(
    yolo_batcher: DynamicBatcher,
    bert_batcher: DynamicBatcher,
) -> None:
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    for bs in (1, 4, 8):
        if bs <= yolo_batcher.max_batch_size:
            for _ in range(5):
                await yolo_batcher.warmup(yolo_batcher.engine.predict_batch, [dummy_img] * bs)
        if bs <= bert_batcher.max_batch_size:
            for _ in range(5):
                await bert_batcher.warmup(
                    bert_batcher.engine.predict_batch, ["OptiServe warmup pass."] * bs
                )


def _decode_image_bytes(raw_bytes: bytes) -> Image.Image:
    pil_img = Image.open(io.BytesIO(raw_bytes))
    return pil_img.convert("RGB")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        backend = os.getenv("OPTISERVE_BACKEND", "tensorrt").strip().lower()
        max_batch_size = int(os.getenv("OPTISERVE_MAX_BATCH_SIZE", "8"))
        max_wait_ms = float(os.getenv("OPTISERVE_MAX_WAIT_MS", "12.0"))

        yolo_engine = YoloEngine(backend=backend, max_batch_size=max_batch_size)
        bert_engine = DistilBertEngine(backend=backend, max_batch_size=max_batch_size)

        yolo_batcher = DynamicBatcher(
            yolo_engine, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms
        )
        bert_batcher = DynamicBatcher(
            bert_engine, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms
        )
        await yolo_batcher.start()
        await bert_batcher.start()
        await _warmup_batchers(yolo_batcher, bert_batcher)

        app.state.backend = backend
        app.state.max_batch_size = max_batch_size
        app.state.max_wait_ms = max_wait_ms
        app.state.models_loaded = ["yolov8s", "distilbert"]
        app.state.yolo_batcher = yolo_batcher
        app.state.bert_batcher = bert_batcher

        try:
            yield
        finally:
            await yolo_batcher.stop()
            await bert_batcher.stop()
            yolo_engine.close()
            bert_engine.close()

    app = FastAPI(title="OptiServe Engine", version="1.0.0", lifespan=lifespan)
    static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        if not static_index.exists():
            raise HTTPException(status_code=404, detail="UI bundle not found.")
        return FileResponse(static_index)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            backend=request.app.state.backend,
            models_loaded=request.app.state.models_loaded,
            max_batch_size=request.app.state.max_batch_size,
            max_wait_ms=request.app.state.max_wait_ms,
        )

    @app.post("/predict/sentiment", response_model=SentimentResponse)
    async def predict_sentiment(
        payload: SentimentRequest, request: Request
    ) -> SentimentResponse:
        result = await request.app.state.bert_batcher.submit(payload.text)
        pred = result["prediction"]
        return SentimentResponse(
            label=pred["label"],
            confidence=pred["confidence"],
            scores=pred["scores"],
            telemetry=result["telemetry"],
        )

    @app.post("/predict/yolo", response_model=YoloResponse)
    async def predict_yolo(
        request: Request, file: UploadFile = File(...)
    ) -> YoloResponse:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        try:
            pil_img = await asyncio.to_thread(_decode_image_bytes, raw_bytes)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid image bytes: {exc}"
            ) from exc

        image_size = [pil_img.width, pil_img.height]
        result = await request.app.state.yolo_batcher.submit(pil_img)
        return YoloResponse(
            detections=result["prediction"],
            image_size=image_size,
            telemetry=result["telemetry"],
        )

    return app


app = create_app()
