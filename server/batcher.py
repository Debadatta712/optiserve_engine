import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class DynamicBatcher:
    """Async micro-batcher backed by asyncio.Queue, asyncio.Future, and a thread-pinned executor."""

    def __init__(
        self,
        engine: Any,
        max_batch_size: int = 8,
        max_wait_ms: float = 12.0,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")

        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self._queue: asyncio.Queue[tuple[Any, float, asyncio.Future] | None] | None = None
        self._worker_task: asyncio.Task | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._queue = asyncio.Queue()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"optiserve-{self.engine.__class__.__name__}",
        )
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._queue is not None:
            await self._queue.put(None)
        if self._worker_task is not None:
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    async def run_in_worker(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Execute a synchronous callable on this batcher's dedicated worker thread."""
        if self._executor is None:
            raise RuntimeError("DynamicBatcher has not been started.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    async def warmup(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run startup warmup on the exact dedicated worker thread used by live batches."""
        return await self.run_in_worker(fn, *args)

    async def submit(self, item: Any) -> dict[str, Any]:
        if not self._running or self._queue is None:
            raise RuntimeError("DynamicBatcher has not been started.")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        enqueue_ts = time.perf_counter()
        await self._queue.put((item, enqueue_ts, future))
        return await future

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            first_entry = await self._queue.get()
            if first_entry is None:
                break

            batch: list[tuple[Any, float, asyncio.Future]] = [first_entry]
            shutdown_requested = False

            # Drain any already-queued items immediately without timer overhead.
            while len(batch) < self.max_batch_size and not self._queue.empty():
                next_entry = self._queue.get_nowait()
                if next_entry is None:
                    shutdown_requested = True
                    break
                batch.append(next_entry)

            deadline = time.perf_counter() + (self.max_wait_ms / 1000.0)
            while len(batch) < self.max_batch_size and not shutdown_requested:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    next_entry = await asyncio.wait_for(
                        self._queue.get(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    break

                if next_entry is None:
                    shutdown_requested = True
                    break
                batch.append(next_entry)

            await self._execute_batch(batch)
            if shutdown_requested:
                break

    async def _execute_batch(
        self, batch: list[tuple[Any, float, asyncio.Future]]
    ) -> None:
        batch_start_ts = time.perf_counter()
        items = [entry[0] for entry in batch]
        try:
            result = await self.run_in_worker(self.engine.predict_batch, items)
        except Exception as exc:
            for _, _, future in batch:
                if not future.done():
                    future.set_exception(exc)
            return

        timings = result["timings_ms"]
        predictions = result["predictions"]
        backend = result["backend"]
        batch_size = result["batch_size"]

        for idx, (_, enqueue_ts, future) in enumerate(batch):
            if future.done():
                continue
            queue_wait_ms = max(0.0, (batch_start_ts - enqueue_ts) * 1000.0)
            total_ms = queue_wait_ms + timings["total_ms"]
            future.set_result(
                {
                    "prediction": predictions[idx],
                    "telemetry": {
                        "backend": backend,
                        "batch_size": batch_size,
                        "queue_wait_ms": round(queue_wait_ms, 3),
                        "preprocess_ms": timings["preprocess_ms"],
                        "inference_ms": timings["inference_ms"],
                        "postprocess_ms": timings["postprocess_ms"],
                        "total_ms": round(total_ms, 3),
                    },
                }
            )
