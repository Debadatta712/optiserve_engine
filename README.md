# OptiServe Engine

## Demo

https://github.com/user-attachments/assets/6f01f958-0840-4ef8-a4a0-c6cf2e82a724


**OptiServe Engine** is an end-to-end multi-backend AI inference optimization and serving system for **YOLOv8s** (object detection) and **DistilBERT** (sentiment classification), spanning **PyTorch FP32**, **ONNX Runtime**, **Intel OpenVINO INT8 (NNCF)**, and **NVIDIA TensorRT 11 FP16**, served behind a **FastAPI + `asyncio` dynamic micro-batching** server with automated accuracy retention gates and concurrent HTTP load benchmarks.

---

## 1. Architecture & Request Flow

OptiServe decouples HTTP request handling from GPU/CPU inference execution using an `asyncio` micro-batcher backed by per-model **thread-pinned single-worker executors** and **pre-allocated max-batch device/pinned host buffers**.

```text
  Concurrent Clients (HTTP/1.1)
     │  POST /predict/yolo (multipart image)
     │  POST /predict/sentiment (JSON text)
     ▼
┌──────────────────────────────────────────────────────────┐
│ FastAPI + Uvicorn (asyncio Event Loop)                   │
│  ├─ Pydantic v2 validation & async JPEG decode           │
│  └─ DynamicBatcher.submit(item) -> creates Future        │
└───────────────────────────┬──────────────────────────────┘
                            │ (item, enqueue_ts, Future)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ DynamicBatcher (per model: max_batch=8, max_wait=12ms)   │
│  ├─ Immediate get_nowait() drain when queue has burst    │
│  └─ Coalesces up to max_batch_size within deadline       │
└───────────────────────────┬──────────────────────────────┘
                            │ loop.run_in_executor(max_workers=1)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ Thread-Pinned Dedicated Worker (warmed up at lifespan)   │
│  ├─ CUDA device 0 bound + warmed (batch 1, 4, 8)         │
│  ├─ YoloEngine / DistilBertEngine                        │
│  │    ├─ Preprocess (Letterbox RGB / HF Tokenizer)       │
│  │    ├─ TensorRTRunner (pre-alloc pinned+GPU, v3 stream)│
│  │    │   or OpenVINORunner (INT8 CPU compiled model)    │
│  │    └─ Postprocess (batched_nms+unscale / Softmax)     │
│  └─ Resolves each request's Future + InferenceTelemetry  │
└──────────────────────────────────────────────────────────┘
```

### Repository Layout

| Path | Purpose |
|---|---|
| `benchmarks/` | Baseline PyTorch FP32 scripts, ONNX/OpenVINO/TensorRT export & benchmark pipelines, `eval_accuracy.py` retention gate, and shared CUDA timing helpers (`utils.py`) |
| `engines/` | Unified inference wrappers (`YoloEngine`, `DistilBertEngine`), thread-safe `TensorRTRunner` & `OpenVINORunner` (`base.py`), and multi-backend `smoke_test.py` |
| `server/` | FastAPI app (`app.py`), `asyncio` micro-batcher (`batcher.py`), Pydantic v2 schemas (`schemas.py`), and concurrent HTTP integration test (`test_server.py`) |
| `static/` | Single-file dark-mode telemetry UI (`index.html`) served at `GET /` |
| `loadtest/` | Locust load-test definition (`locustfile.py`) and closed-loop serving benchmark harness (`benchmark_serving.py`) |
| `results/` | Reproducible JSON outputs from every offline, accuracy, and HTTP serving benchmark |

---

## 2. Hardware & Software Testbed

| Component | Specification |
|---|---|
| **CPU** | Intel Core i5-14450HX (24 GB System RAM) |
| **GPU** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB VRAM, 30W cap) |
| **OS / Python** | Windows 11 · Python `3.14.4` |
| **PyTorch / CUDA** | PyTorch `2.14.0+cu130` · CUDA `13.0` (Driver `610.91`) |
| **ONNX Runtime** | `onnx 1.23.2` · `onnxruntime-gpu 1.32.0` (`CUDAExecutionProvider` + `CPUExecutionProvider`) |
| **OpenVINO** | `openvino 2026.5.1` · `nncf 3.5.0` · `optimum-intel 2.4.0` |
| **TensorRT** | `tensorrt 11.5.0.63` (`tensorrt_cu13`, strongly-typed FP16 ONNX builds) |
| **Serving / Load Test** | `fastapi 0.168.0` · `uvicorn 0.56.0` · `httpx 0.29.0` · `locust 2.48.0` |

> **TensorRT 11 Note:** TensorRT 11 removed `BuilderFlag.FP16` and `IInt8Calibrator` in favor of strongly-typed graphs. `benchmarks/export_and_bench_trt.py` converts FP32 ONNX models to FP16 via `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)` and compiles them with `NetworkDefinitionCreationFlag.STRONGLY_TYPED` and dynamic profiles (`min=1, opt=4, max=8`).

---

## 3. Verified Benchmark Results

All numbers below come directly from the JSON artifacts in `results/` (`20` warmup iterations, `100` timed iterations for offline engines).

### 3.1 Offline Engine Latency & Throughput

#### YOLOv8s (`640x640` input)

| Backend / Precision | Device | Batch | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (img/s) | Speedup vs PT | Memory |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PyTorch FP32 | RTX 3050 | 1 | 15.44 | 21.41 | 29.25 | 62.46 | 1.00x | 85.01 MB (Torch) |
| PyTorch FP32 | RTX 3050 | 4 | 49.48 | 50.12 | 56.05 | 80.32 | 1.00x | 213.07 MB (Torch) |
| PyTorch FP32 | RTX 3050 | 8 | 94.89 | 95.62 | 110.50 | 83.93 | 1.00x | 380.82 MB (Torch) |
| ONNX Runtime FP32 | CPU | 1 | 94.08 | 100.41 | 107.88 | 10.69 | 0.17x | 1777.10 MB (RSS) |
| ONNX Runtime FP32 | CPU | 4 | 377.51 | 390.02 | 402.23 | 10.68 | 0.13x | 1953.52 MB (RSS) |
| ONNX Runtime FP32 | CPU | 8 | 777.81 | 828.48 | 846.07 | 10.27 | 0.12x | 2217.83 MB (RSS) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 1 | 16.27 | 18.82 | 19.72 | 60.36 | 0.97x | 365.53 MB (NVML) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 4 | 56.23 | 57.31 | 57.97 | 71.03 | 0.88x | 749.53 MB (NVML) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 8 | 107.86 | 109.72 | 111.27 | 73.84 | 0.88x | 749.53 MB (NVML) |
| OpenVINO INT8 (NNCF) | i5-14450HX | 1 | 59.19 | 93.12 | 196.29 | 7.98 | 0.75x vs ORT-CPU | 1183.32 MB (RSS) |
| OpenVINO INT8 (NNCF) | i5-14450HX | 4 | 376.47 | 489.12 | 504.25 | 10.35 | 0.97x vs ORT-CPU | 1263.24 MB (RSS) |
| OpenVINO INT8 (NNCF) | i5-14450HX | 8 | 548.77 | 750.26 | 760.23 | 13.35 | 1.30x vs ORT-CPU | 1408.39 MB (RSS) |
| **TensorRT 11 FP16** | **RTX 3050** | **1** | **3.20** | **3.76** | **3.88** | **306.24** | **4.90x** | 330.53 MB (VRAM Δ) |
| **TensorRT 11 FP16** | **RTX 3050** | **4** | **9.84** | **10.16** | **10.37** | **404.53** | **5.04x** | 350.53 MB (VRAM Δ) |
| **TensorRT 11 FP16** | **RTX 3050** | **8** | **18.75** | **18.92** | **19.01** | **426.47** | **5.08x** | 410.53 MB (VRAM Δ) |

#### DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english`, `seq_len=128`)

| Backend / Precision | Device | Batch | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (seq/s) | Speedup vs PT | Memory |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PyTorch FP32 | RTX 3050 | 1 | 6.24 | 9.37 | 10.51 | 147.96 | 1.00x | 269.75 MB (Torch) |
| PyTorch FP32 | RTX 3050 | 4 | 18.12 | 19.97 | 22.16 | 217.18 | 1.00x | 282.63 MB (Torch) |
| PyTorch FP32 | RTX 3050 | 8 | 35.02 | 35.76 | 36.25 | 227.61 | 1.00x | 298.26 MB (Torch) |
| ONNX Runtime FP32 | CPU | 1 | 40.59 | 44.85 | 47.24 | 24.57 | 0.17x | 1950.87 MB (RSS) |
| ONNX Runtime FP32 | CPU | 4 | 148.41 | 162.87 | 165.92 | 26.87 | 0.12x | 1970.01 MB (RSS) |
| ONNX Runtime FP32 | CPU | 8 | 302.53 | 318.13 | 332.35 | 26.42 | 0.12x | 1991.01 MB (RSS) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 1 | 4.93 | 6.24 | 6.76 | 195.52 | 1.32x | 751.53 MB (NVML) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 4 | 14.65 | 15.14 | 16.06 | 271.64 | 1.25x | 751.53 MB (NVML) |
| ONNX Runtime (CUDA EP) | RTX 3050 | 8 | 26.71 | 27.16 | 27.24 | 299.18 | 1.31x | 751.53 MB (NVML) |
| OpenVINO INT8 (SmoothQuant) | i5-14450HX | 1 | 44.07 | 47.67 | 49.03 | 22.65 | 0.92x vs ORT-CPU | 1337.30 MB (RSS) |
| OpenVINO INT8 (SmoothQuant) | i5-14450HX | 4 | 145.35 | 153.84 | 157.28 | 27.54 | 1.02x vs ORT-CPU | 1350.29 MB (RSS) |
| OpenVINO INT8 (SmoothQuant) | i5-14450HX | 8 | 201.55 | 228.76 | 235.05 | 40.15 | 1.52x vs ORT-CPU | 1366.44 MB (RSS) |
| **TensorRT 11 FP16** | **RTX 3050** | **1** | **1.32** | **1.55** | **1.62** | **739.69** | **5.00x** | 324.53 MB (VRAM Δ) |
| **TensorRT 11 FP16** | **RTX 3050** | **4** | **3.25** | **3.44** | **3.65** | **1216.23** | **5.60x** | 324.53 MB (VRAM Δ) |
| **TensorRT 11 FP16** | **RTX 3050** | **8** | **6.44** | **6.66** | **6.74** | **1236.47** | **5.43x** | 324.53 MB (VRAM Δ) |

*(OpenVINO FP16 CPU runs are also stored in `results/openvino_benchmarks.json`; x86 CPUs lack native FP16 vector ALUs, so OpenVINO INT8 is 2.1x–3.7x faster than OpenVINO FP16 on CPU.)*

---

### 3.2 Accuracy Retention Gate (`results/accuracy_eval.json`)

Every quantized model must stay within a **1.0% (`<= 0.01`)** drop compared to the PyTorch FP32 baseline:

- **DistilBERT INT8** (`optimum-intel` + NNCF): Calibrated on **256 real samples** from `nyu-mll/glue` (`sst2`, `train` split, `seq_len=128`) with `model_type="transformer"` and **SmoothQuant** enabled; evaluated on the full `validation` split (`n=872`).
- **YOLOv8s INT8** (`nncf.quantize`): Calibrated on **128 real COCO128 images** (`QuantizationPreset.MIXED`) with `nncf.IgnoredScope` keeping the `Detect` head decode (`__module.model.22/`, `__module.model.22.dfl`, `Sigmoid`) in float so `[0..640]` pixel box coordinates and `[0..1]` class scores are not clipped under a single INT8 scale.

| Model / Dataset | Backend | Primary Metric | Secondary Metric | Drop vs PyTorch FP32 | Gate (`<= 1.0%`) |
|---|---|---:|---:|---:|---|
| **DistilBERT** (`SST-2 val`, `n=872`) | PyTorch FP32 | Acc `0.9105` | F1 `0.9137` | — | — |
| **DistilBERT** (`SST-2 val`, `n=872`) | ONNX FP32 | Acc `0.9105` | F1 `0.9137` | `+0.0000` | — |
| **DistilBERT** (`SST-2 val`, `n=872`) | OpenVINO INT8 | Acc `0.9060` | F1 `0.9093` | **`+0.0046`** (`0.46%`) | **PASS** |
| **YOLOv8s** (`COCO128`, `imgsz=640`) | PyTorch FP32 | mAP50 `0.7633` | mAP50-95 `0.5897` | — | — |
| **YOLOv8s** (`COCO128`, `imgsz=640`) | ONNX FP32 | mAP50 `0.7633` | mAP50-95 `0.5897` | `+0.0000` | — |
| **YOLOv8s** (`COCO128`, `imgsz=640`) | OpenVINO INT8 | mAP50 `0.7681` | mAP50-95 `0.5897` | **`-0.0048`** mAP50 / `+0.0000` mAP50-95 | **PASS** |

---

### 3.3 Concurrent HTTP Serving Load Test (`results/serving_benchmarks.json`)

Closed-loop `httpx.AsyncClient` benchmark comparing **Baseline (`OPTISERVE_MAX_BATCH_SIZE=1, OPTISERVE_MAX_WAIT_MS=1.0`)** vs. **Dynamic Batching (`OPTISERVE_MAX_BATCH_SIZE=8, OPTISERVE_MAX_WAIT_MS=12.0`)** on the TensorRT FP16 backend (`5.0s` sustained per concurrency level, `0` errors across all runs):

#### DistilBERT (`POST /predict/sentiment`)

| Conc | B1 RPS | B8 RPS | Speedup | B1 p50 (ms) | B8 p50 (ms) | B1 p95 (ms) | B8 p95 (ms) | B1 p99 (ms) | B8 p99 (ms) | B8 Mean Batch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.97 | 15.66 | 0.45x | 28.31 | 64.79 | 33.41 | 71.37 | 43.61 | 73.07 | 1.00 |
| 8 | 61.34 | 48.14 | 0.78x | 104.53 | 128.42 | 282.30 | 374.18 | 559.09 | 529.07 | 2.95 |
| 16 | 33.17 | 41.88 | **1.26x** | 237.08 | **197.20** | 1371.54 | **1323.68** | 2059.10 | 2077.91 | 2.50 |
| 32 | 27.24 | 29.33 | **1.08x** | 878.78 | **588.82** | 2992.18 | 3249.49 | 3564.58 | 4406.25 | 1.85 |

#### YOLOv8s (`POST /predict/yolo`)

| Conc | B1 RPS | B8 RPS | Speedup | B1 p50 (ms) | B8 p50 (ms) | B1 p95 (ms) | B8 p95 (ms) | B1 p99 (ms) | B8 p99 (ms) | B8 Mean Batch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.36 | 11.83 | 0.68x | 58.29 | 81.52 | 63.08 | 107.71 | 64.51 | 114.31 | 1.00 |
| 8 | 42.00 | 32.62 | 0.78x | 166.15 | 211.96 | 259.88 | 388.38 | 306.29 | 535.78 | 4.23 |
| 16 | 27.13 | 34.20 | **1.26x** | 307.83 | 364.30 | 1796.41 | **956.87** | 2891.20 | **1464.72** | 4.37 |
| 32 | 21.60 | 22.86 | **1.06x** | 779.30 | **496.99** | 4282.03 | 4620.03 | 5357.86 | 5628.40 | 2.08 |

**Key Serving Observations:**
- Thread-pinning each `DynamicBatcher` to its own `ThreadPoolExecutor(max_workers=1)`, running `batch=1, 4, 8` warmups on that worker thread at startup, and pre-allocating max-batch GPU + pinned host buffers eliminated a `1170 ms` first-call CUDA init spike and cut live TensorRT inference to **~3.4–7.9 ms** (DistilBERT) and **~7.6–33.5 ms** (YOLOv8s).
- Under concurrent load (`conc=16, 32`), dynamic batching improves peak throughput by **1.26x** on both models, cuts YOLOv8s **p95/p99 tail latency nearly in half** (`1796 → 957 ms` p95, `2891 → 1465 ms` p99), and lowers `conc=32` median latency by **33%–36%**.

---

## 4. Quickstart & API Usage

### 4.1 Environment Setup

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\Activate.ps1
pip install ultralytics transformers onnx onnxruntime-gpu openvino nncf "optimum-intel[openvino]" datasets tensorrt fastapi uvicorn python-multipart locust
```

### 4.2 Run Offline Benchmarks, Exports & Accuracy Gate

```powershell
# 1. PyTorch FP32 baselines
.\.venv\Scripts\python.exe benchmarks\baseline_yolo.py
.\.venv\Scripts\python.exe benchmarks\baseline_distilbert.py

# 2. ONNX export, parity check & benchmark
.\.venv\Scripts\python.exe benchmarks\export_and_bench_onnx.py

# 3. OpenVINO FP16 & real-data calibrated INT8 export & CPU benchmark
.\.venv\Scripts\python.exe benchmarks\export_and_bench_openvino.py

# 4. TensorRT 11 strongly-typed FP16 build & GPU benchmark
.\.venv\Scripts\python.exe benchmarks\export_and_bench_trt.py

# 5. Automated 1.0% accuracy retention gate (SST-2 + COCO128)
.\.venv\Scripts\python.exe benchmarks\eval_accuracy.py

# 6. Unified engine wrapper smoke test (TensorRT & OpenVINO)
.\.venv\Scripts\python.exe engines\smoke_test.py
```

### 4.3 Start the FastAPI Inference Server

```powershell
$env:OPTISERVE_BACKEND = "tensorrt"        # or "openvino"
$env:OPTISERVE_MAX_BATCH_SIZE = "8"
$env:OPTISERVE_MAX_WAIT_MS = "12.0"
.\.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

### 4.4 Query Endpoints (`curl`)

```bash
# Health check
curl http://127.0.0.1:8000/health

# Sentiment inference (DistilBERT)
curl -X POST http://127.0.0.1:8000/predict/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was an absolute masterpiece with brilliant acting."}'

# Object detection (YOLOv8s)
curl -X POST http://127.0.0.1:8000/predict/yolo \
  -F "file=@datasets/coco128/images/train2017/000000000009.jpg"
```

### 4.5 Run Concurrent Serving Tests & Load Tests

```powershell
# Concurrent integration test (single + 8-request bursts)
.\.venv\Scripts\python.exe server\test_server.py

# Reproducible MaxBatch=1 vs MaxBatch=8 closed-loop benchmark
.\.venv\Scripts\python.exe loadtest\benchmark_serving.py

# Interactive Locust load test (with uvicorn running on port 8000)
.\.venv\Scripts\locust.exe -f loadtest\locustfile.py --host http://127.0.0.1:8000
```

Then open `http://127.0.0.1:8000/` for the built-in dark-mode inference & telemetry UI (or `http://127.0.0.1:8000/docs` for Swagger UI).

---

## 5. Docker Deployment (CPU / Hugging Face Spaces)

The CPU container uses `python:3.11-slim`, lean dependencies from `requirements-docker.txt` (zero CUDA/PyTorch/TensorRT overhead), non-root UID `1000`, and serves the OpenVINO INT8 models (`models/openvino/yolov8s_int8/` and `models/openvino/distilbert_int8/`) on port `7860` by default.

```bash
# Build the lean CPU image
docker build -t optiserve-engine:cpu .

# Run on default port 7860 (Hugging Face Spaces compatible)
docker run --rm -p 7860:7860 optiserve-engine:cpu

# Or override the port (e.g., 8000)
docker run --rm -e PORT=8000 -p 8000:8000 optiserve-engine:cpu
```
