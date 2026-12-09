import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import run_cuda_benchmark, save_benchmark_json


def benchmark_distilbert(
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    seq_len: int = 128,
    warmup_iters: int = 20,
    bench_iters: int = 100,
    output_json: str = "results/baseline_distilbert.json",
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Cannot run GPU benchmark.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Model: {model_name} | Input: (B, {seq_len}) FP32")
    print(f"Warmup iters: {warmup_iters} | Benchmark iters: {bench_iters}\n")

    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model = model.to(device=device, dtype=torch.float32).eval()
    vocab_size = model.config.vocab_size

    header = (
        f"{'Batch':>5} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | "
        f"{'p99 (ms)':>9} | {'Throughput (seq/s)':>18} | {'Peak VRAM (MB)':>14}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, float | int]] = []
    for batch_size in batch_sizes:
        input_ids = torch.randint(
            0, vocab_size, (batch_size, seq_len), device=device, dtype=torch.long
        )
        attention_mask = torch.ones(
            (batch_size, seq_len), device=device, dtype=torch.long
        )
        metrics = run_cuda_benchmark(
            lambda ids=input_ids, mask=attention_mask: model(
                input_ids=ids, attention_mask=mask
            ),
            batch_size=batch_size,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            device=device,
        )
        results.append(metrics)
        print(
            f"{metrics['batch_size']:>5} | {metrics['p50_ms']:>9.2f} | "
            f"{metrics['p95_ms']:>9.2f} | {metrics['p99_ms']:>9.2f} | "
            f"{metrics['throughput']:>18.2f} | {metrics['peak_vram_mb']:>14.2f}"
        )

    saved_path = save_benchmark_json(
        output_json,
        {
            "model": model_name,
            "framework": "pytorch",
            "precision": "fp32",
            "device": gpu_name,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "seq_len": seq_len,
            "throughput_unit": "sequences/sec",
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
            "results": results,
        },
    )
    print(f"\nSaved metrics to {saved_path}")


if __name__ == "__main__":
    benchmark_distilbert()
