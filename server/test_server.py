import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


BASE_URL = "http://127.0.0.1:8000"
COCO128_DIR = Path("datasets/coco128/images/train2017")

SAMPLE_TEXTS = [
    "This movie was an absolute masterpiece with brilliant acting.",
    "Terrible experience from start to finish, completely broken.",
    "Heartwarming, funny, and genuinely uplifting story.",
    "Boring, repetitive, and a total waste of time.",
    "Remarkable cinematography and unforgettable music.",
    "Awful pacing and wooden dialogue throughout.",
    "One of the best performances I have seen all year.",
    "Disappointing plot with zero emotional payoff.",
]


async def wait_for_health(client: httpx.AsyncClient, proc: subprocess.Popen, timeout_s: float = 120.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
        try:
            resp = await client.get("/health")
            if resp.status_code == 200:
                return resp.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s.")


async def run_tests(proc: subprocess.Popen) -> None:
    image_paths = sorted(COCO128_DIR.glob("*.jpg"))[:8]
    if len(image_paths) < 8:
        raise FileNotFoundError(f"Need at least 8 images in {COCO128_DIR}")
    image_bytes_list = [(p.name, p.read_bytes()) for p in image_paths]

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=30.0, limits=limits, trust_env=False
    ) as client:
        health = await wait_for_health(client, proc)
        print(f"[Health] {health}")
        assert health["status"] == "ok"
        assert health["backend"] == "tensorrt"

        # Invalid image bytes check -> HTTP 400
        bad_resp = await client.post(
            "/predict/yolo",
            files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad_resp.status_code == 400, f"Expected 400, got {bad_resp.status_code}"

        # 1. Single request (concurrency=1)
        print("\n=== Single Request Tests (concurrency=1) ===")
        s_resp = await client.post("/predict/sentiment", json={"text": SAMPLE_TEXTS[0]})
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        st = s_data["telemetry"]
        assert st["batch_size"] == 1
        print(
            f"[Sentiment single] label={s_data['label']} conf={s_data['confidence']:.4f} | "
            f"batch_size={st['batch_size']} queue_wait={st['queue_wait_ms']:.2f}ms "
            f"inference={st['inference_ms']:.2f}ms total={st['total_ms']:.2f}ms"
        )

        y_name, y_bytes = image_bytes_list[0]
        y_resp = await client.post(
            "/predict/yolo", files={"file": (y_name, y_bytes, "image/jpeg")}
        )
        assert y_resp.status_code == 200
        y_data = y_resp.json()
        yt = y_data["telemetry"]
        assert yt["batch_size"] == 1
        assert len(y_data["detections"]) > 0
        print(
            f"[YOLO single] {y_name} size={y_data['image_size']} dets={len(y_data['detections'])} | "
            f"batch_size={yt['batch_size']} queue_wait={yt['queue_wait_ms']:.2f}ms "
            f"inference={yt['inference_ms']:.2f}ms total={yt['total_ms']:.2f}ms"
        )

        # 2. Concurrent burst of 8 simultaneous sentiment requests
        print("\n=== Concurrent Burst: 8 Simultaneous /predict/sentiment ===")
        s_burst = await asyncio.gather(
            *(client.post("/predict/sentiment", json={"text": txt}) for txt in SAMPLE_TEXTS)
        )
        s_batches = []
        for idx, resp in enumerate(s_burst):
            assert resp.status_code == 200
            data = resp.json()
            t = data["telemetry"]
            s_batches.append(t["batch_size"])
            print(
                f"  req[{idx}] label={data['label']:<8} batch_size={t['batch_size']} "
                f"queue_wait_ms={t['queue_wait_ms']:>6.2f} inference_ms={t['inference_ms']:>6.2f} "
                f"total_ms={t['total_ms']:>6.2f}"
            )
        assert max(s_batches) > 1, f"Expected dynamic batching > 1, got {s_batches}"

        # 3. Concurrent burst of 8 simultaneous YOLO image uploads
        print("\n=== Concurrent Burst: 8 Simultaneous /predict/yolo ===")
        y_burst = await asyncio.gather(
            *(
                client.post(
                    "/predict/yolo", files={"file": (name, raw, "image/jpeg")}
                )
                for name, raw in image_bytes_list
            )
        )
        y_batches = []
        for idx, resp in enumerate(y_burst):
            assert resp.status_code == 200
            data = resp.json()
            t = data["telemetry"]
            y_batches.append(t["batch_size"])
            print(
                f"  req[{idx}] ({image_bytes_list[idx][0]}) dets={len(data['detections']):>2} "
                f"batch_size={t['batch_size']} queue_wait_ms={t['queue_wait_ms']:>6.2f} "
                f"inference_ms={t['inference_ms']:>6.2f} total_ms={t['total_ms']:>6.2f}"
            )
        assert max(y_batches) > 1, f"Expected dynamic batching > 1, got {y_batches}"
        print("\nAll concurrent FastAPI dynamic batching tests PASSED!")


def main() -> None:
    env = os.environ.copy()
    env["OPTISERVE_BACKEND"] = "tensorrt"
    env.setdefault("OPTISERVE_MAX_BATCH_SIZE", "8")
    env.setdefault("OPTISERVE_MAX_WAIT_MS", "12.0")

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
            "info",
        ],
        env=env,
    )
    try:
        asyncio.run(run_tests(proc))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
