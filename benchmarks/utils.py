import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


def compute_latency_stats(
    latencies_ms: list[float],
    batch_size: int,
) -> dict[str, float | int]:
    """Compute p50/p95/p99 latency (ms) and throughput from per-iteration timings."""
    total_time_s = sum(latencies_ms) / 1000.0
    return {
        "batch_size": batch_size,
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "throughput": round((batch_size * len(latencies_ms)) / total_time_s, 4),
    }


def run_cuda_benchmark(
    forward_fn: Callable[[], Any],
    batch_size: int,
    warmup_iters: int = 20,
    bench_iters: int = 100,
    device: torch.device | str = "cuda",
) -> dict[str, float | int]:
    """Warm up and benchmark a CUDA callable, returning latency, throughput, and peak VRAM."""
    with torch.inference_mode():
        for _ in range(warmup_iters):
            _ = forward_fn()
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    latencies_ms: list[float] = []

    with torch.inference_mode():
        for _ in range(bench_iters):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            _ = forward_fn()
            torch.cuda.synchronize(device)
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

    stats = compute_latency_stats(latencies_ms, batch_size)
    stats["peak_vram_mb"] = round(
        torch.cuda.max_memory_allocated(device) / (1024 ** 2), 4
    )
    return stats


def save_benchmark_json(output_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write benchmark results to JSON, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
