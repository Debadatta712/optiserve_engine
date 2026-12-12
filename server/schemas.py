from pydantic import BaseModel, Field, field_validator


class InferenceTelemetry(BaseModel):
    backend: str
    batch_size: int
    queue_wait_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class SentimentResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    telemetry: InferenceTelemetry


class DetectionBox(BaseModel):
    box: list[float]
    confidence: float
    class_id: int
    class_name: str


class YoloResponse(BaseModel):
    detections: list[DetectionBox]
    image_size: list[int]
    telemetry: InferenceTelemetry


class HealthResponse(BaseModel):
    status: str
    backend: str
    models_loaded: list[str]
    max_batch_size: int
    max_wait_ms: float
