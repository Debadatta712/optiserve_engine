import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import transformers.utils as tu
import transformers.utils.import_utils as iu

# Skip optional torchaudio if its global CUDA build mismatches PyTorch.
tu.is_torchaudio_available = iu.is_torchaudio_available = lambda: False

import numpy as np
import onnx
import pynvml
import tensorrt as trt
import torch
from onnxruntime.transformers import float16
from transformers import AutoModelForSequenceClassification
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import compute_latency_stats, save_benchmark_json


TRT_TO_TORCH_DTYPE: dict[trt.DataType, torch.dtype] = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
    trt.int64: torch.int64,
    trt.int8: torch.int8,
    trt.bool: torch.bool,
}


def _get_gpu_vram_used_mb() -> float:
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    return pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024 ** 2)


def build_trt_fp16_engine(
    onnx_path: Path,
    engine_path: Path,
    profiles: list[dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]],
    workspace_bytes: int = 1 << 30,
    force_rebuild: bool = False,
) -> Path:
    """Convert an FP32 ONNX model to FP16 and build a TensorRT 11 strongly-typed engine."""
    if engine_path.exists() and not force_rebuild:
        print(
            f"Reusing existing TensorRT engine ({engine_path.stat().st_size / (1024 ** 2):.2f} MB) -> {engine_path}"
        )
        return engine_path
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Converting {onnx_path} -> FP16 ONNX for TensorRT {trt.__version__}...")
    fp16_onnx = float16.convert_float_to_float16(
        onnx.load(str(onnx_path)), keep_io_types=True
    )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)

    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(fp16_onnx.SerializeToString()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Failed to parse FP16 ONNX {onnx_path}:\n{errors}")

    for prof_spec in profiles:
        profile = builder.create_optimization_profile()
        for input_name, (min_shape, opt_shape, max_shape) in prof_spec.items():
            profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

    print(f"Building TensorRT FP16 engine -> {engine_path} ...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network failed for {onnx_path}")

    engine_path.write_bytes(bytes(serialized))
    print(f"Saved TensorRT engine ({engine_path.stat().st_size / (1024 ** 2):.2f} MB) -> {engine_path}")

    del serialized, parser, network, config, builder
    gc.collect()
    return engine_path


class TrtRunner:
    """Thin TensorRT 11 execution wrapper using PyTorch CUDA tensors and streams."""

    def __init__(self, engine_path: Path) -> None:
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def prepare_buffers(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        for name in self.input_names:
            tensor = inputs[name]
            self.context.set_input_shape(name, tuple(tensor.shape))
            self.context.set_tensor_address(name, int(tensor.data_ptr()))

        outputs: dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = TRT_TO_TORCH_DTYPE[self.engine.get_tensor_dtype(name)]
            out_tensor = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, int(out_tensor.data_ptr()))
            outputs[name] = out_tensor
        return outputs

    def execute_bound(self) -> None:
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")

    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = self.prepare_buffers(inputs)
        self.stream.wait_stream(torch.cuda.current_stream())
        self.execute_bound()
        self.stream.synchronize()
        return outputs

    def close(self) -> None:
        del self.context
        del self.engine
        del self.runtime
        gc.collect()
        torch.cuda.empty_cache()


def check_yolo_parity(engine_path: Path, img_size: int = 640) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    sample_np = rng.random((1, 3, img_size, img_size), dtype=np.float32)

    yolo = YOLO("yolov8s.pt")
    pt_model = yolo.model.cuda().eval()
    with torch.inference_mode():
        pt_raw = pt_model(torch.from_numpy(sample_np).cuda())
    pt_out = pt_raw[0] if isinstance(pt_raw, (tuple, list)) else pt_raw
    pt_np = pt_out.cpu().numpy()
    del pt_model, yolo
    torch.cuda.empty_cache()
    gc.collect()

    runner = TrtRunner(engine_path)
    inp_name = runner.input_names[0]
    trt_out = runner.run({inp_name: torch.from_numpy(sample_np).cuda()})
    trt_np = next(iter(trt_out.values())).cpu().numpy()
    runner.close()

    if not np.isfinite(trt_np).all():
        raise RuntimeError("YOLOv8s TensorRT FP16 output contains NaN or Inf!")

    max_abs_diff = float(np.max(np.abs(pt_np - trt_np)))
    cls_max_abs_diff = float(np.max(np.abs(pt_np[:, 4:, :] - trt_np[:, 4:, :])))
    mask = np.abs(pt_np) > 1e-2
    max_rel_diff = float(np.max(np.abs(pt_np[mask] - trt_np[mask]) / np.abs(pt_np[mask])))

    print(
        f"[Parity] YOLOv8s TRT FP16 vs PyTorch FP32: "
        f"max_abs_diff={max_abs_diff:.6e}, cls_max_abs={cls_max_abs_diff:.6e}, "
        f"max_rel_diff={max_rel_diff:.6e}"
    )
    return {
        "max_abs_diff": max_abs_diff,
        "cls_max_abs_diff": cls_max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "finite": True,
    }


def check_distilbert_parity(
    engine_path: Path,
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    seq_len: int = 128,
) -> dict[str, Any]:
    pt_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, local_files_only=True
    ).cuda().eval()
    vocab_size = pt_model.config.vocab_size

    rng = np.random.default_rng(42)
    ids_np = rng.integers(0, vocab_size, size=(1, seq_len), dtype=np.int64)
    mask_np = np.ones((1, seq_len), dtype=np.int64)

    with torch.inference_mode():
        pt_np = (
            pt_model(
                input_ids=torch.from_numpy(ids_np).cuda(),
                attention_mask=torch.from_numpy(mask_np).cuda(),
            )
            .logits.cpu()
            .numpy()
        )
    del pt_model
    torch.cuda.empty_cache()
    gc.collect()

    runner = TrtRunner(engine_path)
    trt_out = runner.run(
        {
            "input_ids": torch.from_numpy(ids_np).cuda(),
            "attention_mask": torch.from_numpy(mask_np).cuda(),
        }
    )
    trt_np = next(iter(trt_out.values())).cpu().numpy()
    runner.close()

    if not np.isfinite(trt_np).all():
        raise RuntimeError("DistilBERT TensorRT FP16 output contains NaN or Inf!")

    max_abs_diff = float(np.max(np.abs(pt_np - trt_np)))
    print(
        f"[Parity] DistilBERT TRT FP16 vs PyTorch FP32: "
        f"max_abs_diff={max_abs_diff:.6e}"
    )
    return {
        "max_abs_diff": max_abs_diff,
        "finite": True,
    }


def benchmark_trt_engine(
    model_label: str,
    engine_path: Path,
    input_builder,
    idle_vram_mb: float,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup_iters: int = 20,
    bench_iters: int = 100,
    unit_label: str = "img/s",
) -> list[dict[str, float | int]]:
    runner = TrtRunner(engine_path)

    print(f"\n=== {model_label} | TensorRT FP16 ===")
    header = (
        f"{'Batch':>5} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | "
        f"{'p99 (ms)':>9} | {f'Throughput ({unit_label})':>20} | {'Peak VRAM (MB)':>14}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, float | int]] = []
    for batch_size in batch_sizes:
        inputs = input_builder(runner, batch_size)
        _ = runner.prepare_buffers(inputs)
        torch.cuda.synchronize()

        for _ in range(warmup_iters):
            runner.execute_bound()
        runner.stream.synchronize()

        peak_total_vram_mb = _get_gpu_vram_used_mb()
        latencies_ms: list[float] = []

        for _ in range(bench_iters):
            runner.stream.synchronize()
            start = time.perf_counter()
            runner.execute_bound()
            runner.stream.synchronize()
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

            cur_vram = _get_gpu_vram_used_mb()
            if cur_vram > peak_total_vram_mb:
                peak_total_vram_mb = cur_vram

        stats = compute_latency_stats(latencies_ms, batch_size)
        stats["peak_vram_mb"] = round(max(0.0, peak_total_vram_mb - idle_vram_mb), 4)
        stats["total_gpu_vram_used_mb"] = round(peak_total_vram_mb, 4)
        rows.append(stats)

        print(
            f"{stats['batch_size']:>5} | {stats['p50_ms']:>9.2f} | "
            f"{stats['p95_ms']:>9.2f} | {stats['p99_ms']:>9.2f} | "
            f"{stats['throughput']:>20.2f} | {stats['peak_vram_mb']:>14.2f}"
        )

    runner.close()
    return rows


def print_comparison_table(
    title: str,
    baseline_json: Path,
    trt_rows: list[dict[str, float | int]],
    unit_label: str,
) -> None:
    if not baseline_json.exists():
        return
    pt_data = json.loads(baseline_json.read_text(encoding="utf-8"))
    pt_by_batch = {r["batch_size"]: r for r in pt_data["results"]}

    print(f"\n=== {title}: PyTorch FP32 vs TensorRT FP16 ===")
    header = (
        f"{'Batch':>5} | {'PT p50 (ms)':>11} | {'TRT p50 (ms)':>12} | "
        f"{'PT ' + unit_label:>11} | {'TRT ' + unit_label:>12} | {'Speedup':>8} | "
        f"{'PT VRAM (MB)':>12} | {'TRT VRAM (MB)':>13}"
    )
    print(header)
    print("-" * len(header))
    for trt_r in trt_rows:
        bs = trt_r["batch_size"]
        pt_r = pt_by_batch[bs]
        speedup = trt_r["throughput"] / pt_r["throughput"]
        print(
            f"{bs:>5} | {pt_r['p50_ms']:>11.2f} | {trt_r['p50_ms']:>12.2f} | "
            f"{pt_r['throughput']:>11.2f} | {trt_r['throughput']:>12.2f} | "
            f"{speedup:>7.2f}x | {pt_r['peak_vram_mb']:>12.2f} | {trt_r['peak_vram_mb']:>13.2f}"
        )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    pynvml.nvmlInit()
    try:
        idle_vram_mb = _get_gpu_vram_used_mb()
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU: {gpu_name}")
        print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda}) | TensorRT: {trt.__version__}")
        print(f"Idle GPU VRAM baseline: {idle_vram_mb:.2f} MB\n")

        yolo_engine = build_trt_fp16_engine(
            onnx_path=Path("models/yolov8s.onnx"),
            engine_path=Path("models/tensorrt/yolov8s_fp16.engine"),
            profiles=[{"images": ((1, 3, 640, 640), (4, 3, 640, 640), (8, 3, 640, 640))}],
        )
        bert_engine = build_trt_fp16_engine(
            onnx_path=Path("models/distilbert.onnx"),
            engine_path=Path("models/tensorrt/distilbert_fp16.engine"),
            profiles=[
                {
                    "input_ids": ((1, 128), (4, 128), (8, 128)),
                    "attention_mask": ((1, 128), (4, 128), (8, 128)),
                }
            ],
        )

        print()
        yolo_parity = check_yolo_parity(yolo_engine)
        bert_parity = check_distilbert_parity(bert_engine)

        def yolo_inputs(runner: TrtRunner, batch_size: int) -> dict[str, torch.Tensor]:
            inp_name = runner.input_names[0]
            return {inp_name: torch.rand((batch_size, 3, 640, 640), device="cuda", dtype=torch.float32)}

        def bert_inputs(_runner: TrtRunner, batch_size: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.randint(0, 30522, (batch_size, 128), device="cuda", dtype=torch.int64),
                "attention_mask": torch.ones((batch_size, 128), device="cuda", dtype=torch.int64),
            }

        yolo_rows = benchmark_trt_engine(
            model_label="YOLOv8s (640x640)",
            engine_path=yolo_engine,
            input_builder=yolo_inputs,
            idle_vram_mb=idle_vram_mb,
            unit_label="img/s",
        )
        bert_rows = benchmark_trt_engine(
            model_label="DistilBERT (seq_len=128)",
            engine_path=bert_engine,
            input_builder=bert_inputs,
            idle_vram_mb=idle_vram_mb,
            unit_label="seq/s",
        )

        print_comparison_table("YOLOv8s", Path("results/baseline_yolo.json"), yolo_rows, "img/s")
        print_comparison_table("DistilBERT", Path("results/baseline_distilbert.json"), bert_rows, "seq/s")

        payload = {
            "tensorrt_version": trt.__version__,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": gpu_name,
            "precision": "fp16",
            "idle_vram_baseline_mb": round(idle_vram_mb, 4),
            "warmup_iters": 20,
            "bench_iters": 100,
            "parity_vs_pytorch_fp32": {
                "yolov8s": yolo_parity,
                "distilbert": bert_parity,
            },
            "benchmarks": {
                "yolov8s": yolo_rows,
                "distilbert": bert_rows,
            },
        }
        saved = save_benchmark_json("results/tensorrt_benchmarks.json", payload)
        print(f"\nSaved TensorRT benchmarks to {saved}")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
