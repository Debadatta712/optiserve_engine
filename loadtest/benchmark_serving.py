import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.utils import save_benchmark_json


BASE_URL = "http://127.0.0.1:8000"
COCO128_DIR = Path("datasets/coco128/images/train2017")
CONCURRENCY_LEVELS = (1, 8, 16, 32)
DURATION_SECONDS = 5.0

SAMPLE_TEXTS = [
    "This movie was an absolute masterpiece with brilliant acting.",
    "Terrible experience from start to finish, completely broken.",
    "Heartwarming, funny, and genuinely uplifting story.",
    "Boring, repetitive, and a total waste of two hours.",
    "Remarkable cinematography and unforgettable music throughout.",
    "Awful pacing and wooden dialogue that ruined the plot.",
    "One of the best performances I have seen all year.",
    "Disappointing sequel with zero emotional payoff.",
]


def _load_image_pool(count: int = 8) -> list[tuple[str, bytes]]:
    paths = sorted(COCO128_DIR.glob("*.jpg"))[:count]
    if len(paths) < count:
        raise FileNotFoundError(
            f"Expected at least {count} images in {COCO128_DIR}, found {len(paths)}."
        )
    return [(p.name, p.read_bytes()) for p in paths]


async def _wait_for_health(
    client: httpx.AsyncClient,
    proc: subprocess.Popen,
    expected_max_batch: int,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
        try:
            resp = await client.get("/health")
            if resp.status_code == 200:
                data = resp.json()
                assert data["max_batch_size"] == expected_max_batch
                return data
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s.")


async def _run_closed_loop_level(
    client: httpx.AsyncClient,
    endpoint: str,
    concurrency: int,
    duration_s: float,
    request_factory,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    batch_sizes: list[int] = []
    errors = 0
    counter = 0
    end_deadline = time.perf_counter() + duration_s

    async def worker() -> None:
        nonlocal errors, counter
        while time.perf_counter() < end_deadline:
            idx = counter
            counter += 1
            t0 = time.perf_counter()
            try:
                resp = await request_factory(client, idx)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    latencies_ms.append(elapsed_ms)
                    batch_sizes.append(int(resp.json()["telemetry"]["batch_size"]))
                else:
                    errors += 1
            except Exception:
                errors += 1

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall_s = max(1e-6, time.perf_counter() - wall_start)

    total_ok = len(latencies_ms)
    total_reqs = total_ok + errors
    return {
        "concurrency": concurrency,
        "duration_s": round(wall_s, 3),
        "total_requests": total_reqs,
        "errors": errors,
        "error_rate": round(errors / max(1, total_reqs), 6),
        "rps": round(total_ok / wall_s, 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else 0.0,
        "mean_batch_size": round(float(np.mean(batch_sizes)), 2) if batch_sizes else 0.0,
    }


async def _benchmark_server_config(
    config_name: str,
    max_batch_size: int,
    max_wait_ms: float,
    image_pool: list[tuple[str, bytes]],
) -> dict[str, Any]:
    env = os.environ.copy()
    env["OPTISERVE_BACKEND"] = "tensorrt"
    env["OPTISERVE_MAX_BATCH_SIZE"] = str(max_batch_size)
    env["OPTISERVE_MAX_WAIT_MS"] = str(max_wait_ms)

    print(
        f"\n>>> Starting server [{config_name}]: "
        f"OPTISERVE_MAX_BATCH_SIZE={max_batch_size}, OPTISERVE_MAX_WAIT_MS={max_wait_ms}"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--log-level",
            "warning",
        ],
        env=env,
    )

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    try:
        async with httpx.AsyncClient(
            base_url=BASE_URL, timeout=30.0, limits=limits, trust_env=False
        ) as client:
            health = await _wait_for_health(client, proc, expected_max_batch=max_batch_size)
            print(f"Server ready: {health}")

            async def send_sentiment(c: httpx.AsyncClient, idx: int) -> httpx.Response:
                text = SAMPLE_TEXTS[idx % len(SAMPLE_TEXTS)]
                return await c.post("/predict/sentiment", json={"text": text})

            async def send_yolo(c: httpx.AsyncClient, idx: int) -> httpx.Response:
                name, raw = image_pool[idx % len(image_pool)]
                return await c.post(
                    "/predict/yolo", files={"file": (name, raw, "image/jpeg")}
                )

            # Warm up client connection pool + server routes
            await asyncio.gather(*(send_sentiment(client, i) for i in range(4)))
            await asyncio.gather(*(send_yolo(client, i) for i in range(4)))

            sentiment_rows: list[dict[str, Any]] = []
            for conc in CONCURRENCY_LEVELS:
                row = await _run_closed_loop_level(
                    client, "/predict/sentiment", conc, DURATION_SECONDS, send_sentiment
                )
                sentiment_rows.append(row)
                print(
                    f"  [Sentiment | conc={conc:>2}] rps={row['rps']:>7.2f} "
                    f"p50={row['p50_ms']:>6.2f}ms p95={row['p95_ms']:>6.2f}ms "
                    f"p99={row['p99_ms']:>6.2f}ms mean_batch={row['mean_batch_size']:>4.2f} "
                    f"errs={row['errors']}"
                )

            yolo_rows: list[dict[str, Any]] = []
            for conc in CONCURRENCY_LEVELS:
                row = await _run_closed_loop_level(
                    client, "/predict/yolo", conc, DURATION_SECONDS, send_yolo
                )
                yolo_rows.append(row)
                print(
                    f"  [YOLOv8s   | conc={conc:>2}] rps={row['rps']:>7.2f} "
                    f"p50={row['p50_ms']:>6.2f}ms p95={row['p95_ms']:>6.2f}ms "
                    f"p99={row['p99_ms']:>6.2f}ms mean_batch={row['mean_batch_size']:>4.2f} "
                    f"errs={row['errors']}"
                )

            return {
                "max_batch_size": max_batch_size,
                "max_wait_ms": max_wait_ms,
                "sentiment": sentiment_rows,
                "yolo": yolo_rows,
            }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        await asyncio.sleep(1.0)


def _print_comparison_table(
    title: str,
    baseline_rows: list[dict[str, Any]],
    batched_rows: list[dict[str, Any]],
) -> None:
    print(f"\n=== {title}: MaxBatch=1 vs. MaxBatch=8 (TensorRT FP16) ===")
    header = (
        f"{'Conc':>4} | {'B1 RPS':>8} | {'B8 RPS':>8} | {'Speedup':>7} | "
        f"{'B1 p50':>8} | {'B8 p50':>8} | {'B1 p95':>8} | {'B8 p95':>8} | "
        f"{'B1 p99':>8} | {'B8 p99':>8} | {'B8 Batch':>8}"
    )
    print(header)
    print("-" * len(header))
    for r1, r8 in zip(baseline_rows, batched_rows):
        speedup = r8["rps"] / max(1e-6, r1["rps"])
        print(
            f"{r1['concurrency']:>4} | {r1['rps']:>8.2f} | {r8['rps']:>8.2f} | "
            f"{speedup:>6.2f}x | {r1['p50_ms']:>8.2f} | {r8['p50_ms']:>8.2f} | "
            f"{r1['p95_ms']:>8.2f} | {r8['p95_ms']:>8.2f} | "
            f"{r1['p99_ms']:>8.2f} | {r8['p99_ms']:>8.2f} | {r8['mean_batch_size']:>8.2f}"
        )


async def async_main() -> None:
    image_pool = _load_image_pool(8)

    baseline = await _benchmark_server_config(
        config_name="no_batching",
        max_batch_size=1,
        max_wait_ms=1.0,
        image_pool=image_pool,
    )
    batched = await _benchmark_server_config(
        config_name="dynamic_batching",
        max_batch_size=8,
        max_wait_ms=12.0,
        image_pool=image_pool,
    )

    _print_comparison_table("DistilBERT (/predict/sentiment)", baseline["sentiment"], batched["sentiment"])
    _print_comparison_table("YOLOv8s (/predict/yolo)", baseline["yolo"], batched["yolo"])

    payload = {
        "backend": "tensorrt",
        "duration_per_level_s": DURATION_SECONDS,
        "concurrency_levels": list(CONCURRENCY_LEVELS),
        "configs": {
            "no_batching": baseline,
            "dynamic_batching": batched,
        },
    }
    saved = save_benchmark_json("results/serving_benchmarks.json", payload)
    print(f"\nSaved serving benchmarks to {saved}")


if __name__ == "__main__":
    asyncio.run(async_main())
