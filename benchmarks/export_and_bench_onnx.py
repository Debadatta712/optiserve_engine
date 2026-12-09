import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
import pynvml
import torch
from transformers import AutoModelForSequenceClassification
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import compute_latency_stats, save_benchmark_json


def _preload_ort_dlls() -> None:
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"Warning: ort.preload_dlls() failed: {exc}")


def _get_gpu_vram_used_mb() -> float:
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return info.used / (1024 ** 2)


def export_yolov8_onnx(
    weights: str = "yolov8s.pt",
    output_path: str = "models/yolov8s.onnx",
    img_size: int = 640,
) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(weights)
    exported = Path(yolo.export(format="onnx", imgsz=img_size, dynamic=True))
    if exported.resolve() != dest.resolve():
        shutil.move(str(exported), str(dest))
    print(f"Exported YOLOv8s ONNX -> {dest}")
    return dest


def export_distilbert_onnx(
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    output_path: str = "models/distilbert.onnx",
    seq_len: int = 128,
) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name).cpu().eval()
    vocab_size = model.config.vocab_size
    dummy_ids = torch.randint(0, vocab_size, (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(dest),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported DistilBERT ONNX -> {dest}")
    return dest


def create_ort_session(
    onnx_path: Path,
    provider: str | tuple[str, dict[str, Any]],
) -> ort.InferenceSession:
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.log_severity_level = 3
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=[provider],
    )
    provider_name = provider[0] if isinstance(provider, tuple) else provider
    active = session.get_providers()
    if provider_name not in active:
        raise RuntimeError(f"Requested {provider_name}, got {active}")
    return session


def verify_yolo_parity(
    onnx_path: Path,
    providers: list[str],
    weights: str = "yolov8s.pt",
    img_size: int = 640,
    tol: float = 1e-3,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    sample_np = rng.random((1, 3, img_size, img_size), dtype=np.float32)

    yolo = YOLO(weights)
    pt_model = yolo.model.cpu().eval()
    with torch.inference_mode():
        pt_raw = pt_model(torch.from_numpy(sample_np))
    pt_out = pt_raw[0] if isinstance(pt_raw, (tuple, list)) else pt_raw
    pt_np = pt_out.numpy()

    parity_results: dict[str, Any] = {}
    checks: list[tuple[str, str | tuple[str, dict[str, Any]]]] = []
    for p in providers:
        checks.append((p, p))
        if p == "CUDAExecutionProvider":
            checks.append(("CUDAExecutionProvider (use_tf32=0)", (p, {"use_tf32": 0})))

    for label, provider_cfg in checks:
        session = create_ort_session(onnx_path, provider_cfg)
        input_name = session.get_inputs()[0].name
        ort_np = session.run(None, {input_name: sample_np})[0]

        max_abs_diff = float(np.max(np.abs(pt_np - ort_np)))
        cls_max_abs_diff = float(np.max(np.abs(pt_np[:, 4:, :] - ort_np[:, 4:, :])))
        mask = np.abs(pt_np) > 1e-2
        max_rel_diff = float(np.max(np.abs(pt_np[mask] - ort_np[mask]) / np.abs(pt_np[mask])))

        strict_pass = max_abs_diff < tol
        cls_pass = cls_max_abs_diff < tol
        parity_results[label] = {
            "max_abs_diff": max_abs_diff,
            "cls_max_abs_diff": cls_max_abs_diff,
            "max_rel_diff": max_rel_diff,
            "tolerance": tol,
            "strict_max_abs_passed": strict_pass,
            "cls_passed": cls_pass,
        }
        status = "PASS" if strict_pass else f"WARN (cls<1e-3: {'PASS' if cls_pass else 'FAIL'})"
        print(
            f"[Parity] YOLOv8s ({label}): max_abs_diff={max_abs_diff:.6e}, "
            f"cls_max_abs={cls_max_abs_diff:.6e}, max_rel_diff={max_rel_diff:.6e} -> {status}"
        )
        if not cls_pass:
            raise AssertionError(
                f"YOLOv8s class score parity failed for {label}: {cls_max_abs_diff} >= {tol}"
            )
        del session
        gc.collect()
    return parity_results


def verify_distilbert_parity(
    onnx_path: Path,
    providers: list[str],
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    seq_len: int = 128,
    tol: float = 1e-3,
) -> dict[str, Any]:
    pt_model = AutoModelForSequenceClassification.from_pretrained(model_name).cpu().eval()
    vocab_size = pt_model.config.vocab_size

    rng = np.random.default_rng(42)
    ids_np = rng.integers(0, vocab_size, size=(1, seq_len), dtype=np.int64)
    mask_np = np.ones((1, seq_len), dtype=np.int64)

    with torch.inference_mode():
        pt_np = pt_model(
            input_ids=torch.from_numpy(ids_np),
            attention_mask=torch.from_numpy(mask_np),
        ).logits.numpy()

    parity_results: dict[str, Any] = {}
    for provider in providers:
        session = create_ort_session(onnx_path, provider)
        ort_np = session.run(
            ["logits"], {"input_ids": ids_np, "attention_mask": mask_np}
        )[0]
        max_abs_diff = float(np.max(np.abs(pt_np - ort_np)))
        passed = max_abs_diff < tol
        parity_results[provider] = {
            "max_abs_diff": max_abs_diff,
            "tolerance": tol,
            "passed": passed,
        }
        status = "PASS" if passed else "FAIL"
        print(
            f"[Parity] DistilBERT ({provider}): max_abs_diff={max_abs_diff:.6e} -> {status}"
        )
        if not passed:
            raise AssertionError(
                f"DistilBERT parity failed for {provider}: {max_abs_diff} >= {tol}"
            )
        del session
        gc.collect()
    return parity_results


def benchmark_ort_session(
    model_label: str,
    onnx_path: Path,
    provider: str,
    input_builder,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup_iters: int = 20,
    bench_iters: int = 100,
    unit_label: str = "samples/s",
) -> list[dict[str, float | int]]:
    session = create_ort_session(onnx_path, provider)
    proc = psutil.Process()
    is_cuda = provider == "CUDAExecutionProvider"
    mem_label = "Peak VRAM (MB)" if is_cuda else "Peak RSS (MB)"

    print(f"\n=== {model_label} | ONNX Runtime ({provider}) ===")
    header = (
        f"{'Batch':>5} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | "
        f"{'p99 (ms)':>9} | {f'Throughput ({unit_label})':>20} | {mem_label:>14}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, float | int]] = []
    for batch_size in batch_sizes:
        feeds = input_builder(session, batch_size)

        for _ in range(warmup_iters):
            _ = session.run(None, feeds)

        peak_mem_mb = (
            _get_gpu_vram_used_mb()
            if is_cuda
            else proc.memory_info().rss / (1024 ** 2)
        )
        latencies_ms: list[float] = []

        for _ in range(bench_iters):
            start = time.perf_counter()
            _ = session.run(None, feeds)
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

            current_mem = (
                _get_gpu_vram_used_mb()
                if is_cuda
                else proc.memory_info().rss / (1024 ** 2)
            )
            if current_mem > peak_mem_mb:
                peak_mem_mb = current_mem

        stats = compute_latency_stats(latencies_ms, batch_size)
        stats["peak_mem_mb"] = round(peak_mem_mb, 4)
        rows.append(stats)

        print(
            f"{stats['batch_size']:>5} | {stats['p50_ms']:>9.2f} | "
            f"{stats['p95_ms']:>9.2f} | {stats['p99_ms']:>9.2f} | "
            f"{stats['throughput']:>20.2f} | {stats['peak_mem_mb']:>14.2f}"
        )

    del session
    gc.collect()
    return rows


def detect_working_providers(onnx_path: Path) -> list[str]:
    candidates = []
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        candidates.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available:
        candidates.append("CPUExecutionProvider")

    working: list[str] = []
    for provider in candidates:
        try:
            sess = create_ort_session(onnx_path, provider)
            feeds = {}
            for inp in sess.get_inputs():
                shape = [1 if isinstance(d, str) or d is None else d for d in inp.shape]
                dtype = np.int64 if "int64" in inp.type else np.float32
                feeds[inp.name] = np.zeros(shape, dtype=dtype)
            sess.run(None, feeds)
            working.append(provider)
            del sess
            gc.collect()
        except Exception as exc:
            print(f"Skipping {provider} (unavailable at runtime): {exc}")
    return working


def main() -> None:
    _preload_ort_dlls()
    pynvml.nvmlInit()

    try:
        yolo_onnx = export_yolov8_onnx()
        bert_onnx = export_distilbert_onnx()

        providers = detect_working_providers(bert_onnx)
        print(f"\nActive ONNX Runtime providers: {providers}\n")

        yolo_parity = verify_yolo_parity(yolo_onnx, providers)
        bert_parity = verify_distilbert_parity(bert_onnx, providers)

        rng = np.random.default_rng(123)

        def yolo_inputs(session: ort.InferenceSession, batch_size: int) -> dict[str, np.ndarray]:
            inp_name = session.get_inputs()[0].name
            return {inp_name: rng.random((batch_size, 3, 640, 640), dtype=np.float32)}

        def bert_inputs(_session: ort.InferenceSession, batch_size: int) -> dict[str, np.ndarray]:
            return {
                "input_ids": rng.integers(0, 30522, size=(batch_size, 128), dtype=np.int64),
                "attention_mask": np.ones((batch_size, 128), dtype=np.int64),
            }

        payload: dict[str, Any] = {
            "ort_version": ort.__version__,
            "providers": providers,
            "warmup_iters": 20,
            "bench_iters": 100,
            "parity": {
                "yolov8s": yolo_parity,
                "distilbert": bert_parity,
            },
            "benchmarks": {
                "yolov8s": {},
                "distilbert": {},
            },
        }

        for provider in providers:
            payload["benchmarks"]["yolov8s"][provider] = benchmark_ort_session(
                model_label="YOLOv8s (640x640 FP32)",
                onnx_path=yolo_onnx,
                provider=provider,
                input_builder=yolo_inputs,
                unit_label="img/s",
            )
            payload["benchmarks"]["distilbert"][provider] = benchmark_ort_session(
                model_label="DistilBERT (seq_len=128 FP32)",
                onnx_path=bert_onnx,
                provider=provider,
                input_builder=bert_inputs,
                unit_label="seq/s",
            )

        saved_path = save_benchmark_json("results/onnx_benchmarks.json", payload)
        print(f"\nSaved ONNX benchmarks to {saved_path}")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
