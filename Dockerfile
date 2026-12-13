FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY --chown=user:user engines/ ./engines/
COPY --chown=user:user server/ ./server/
COPY --chown=user:user static/ ./static/
COPY --chown=user:user models/openvino/yolov8s_int8/ ./models/openvino/yolov8s_int8/
COPY --chown=user:user models/openvino/distilbert_int8/ ./models/openvino/distilbert_int8/

USER user

ENV PORT=7860 \
    OPTISERVE_BACKEND=openvino \
    OPTISERVE_MAX_BATCH_SIZE=8 \
    OPTISERVE_MAX_WAIT_MS=12.0 \
    OPENVINO_TELEMETRY_OPTOUT=1 \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
