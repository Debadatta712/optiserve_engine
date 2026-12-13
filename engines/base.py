import gc
import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

try:
    import transformers.utils as tu
    import transformers.utils.import_utils as iu

    # Skip optional torchaudio if its global CUDA build mismatches PyTorch.
    tu.is_torchaudio_available = iu.is_torchaudio_available = lambda: False
except ImportError:
    pass

import numpy as np
import openvino as ov


BackendType = Literal["tensorrt", "openvino"]


class TensorRTRunner:
    """Thread-safe TensorRT 11 runner with pre-allocated max-batch GPU/pinned buffers."""

    def __init__(self, engine_path: Path, max_batch_size: int = 8) -> None:
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for TensorRT backend.")
        if not engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        self._trt = trt
        self._torch = torch
        trt_to_torch_dtype: dict[Any, Any] = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.int8: torch.int8,
            trt.bool: torch.bool,
        }

        torch.cuda.set_device(0)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=0)
        self._lock = threading.Lock()
        self._bound_threads: set[int] = {threading.get_ident()}
        self.max_batch_size = max_batch_size

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self._gpu_inputs: dict[str, Any] = {}
        self._host_inputs: dict[str, Any] = {}
        self._gpu_outputs: dict[str, Any] = {}
        self._host_outputs: dict[str, Any] = {}

        # Pre-allocate reusable max-batch GPU + pinned host buffers to avoid per-call cudaMalloc.
        for name in self.input_names:
            _, _, prof_max = self.engine.get_tensor_profile_shape(name, 0)
            capped_bs = min(max_batch_size, int(prof_max[0]))
            self.max_batch_size = capped_bs
            max_shape = (capped_bs, *prof_max[1:])
            dtype = trt_to_torch_dtype[self.engine.get_tensor_dtype(name)]
            self._gpu_inputs[name] = torch.empty(max_shape, dtype=dtype, device="cuda:0")
            self._host_inputs[name] = torch.empty(max_shape, dtype=dtype, pin_memory=True)
            self.context.set_input_shape(name, max_shape)
            self.context.set_tensor_address(name, int(self._gpu_inputs[name].data_ptr()))

        for name in self.output_names:
            max_out_shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt_to_torch_dtype[self.engine.get_tensor_dtype(name)]
            self._gpu_outputs[name] = torch.empty(max_out_shape, dtype=dtype, device="cuda:0")
            self._host_outputs[name] = torch.empty(max_out_shape, dtype=dtype, pin_memory=True)
            self.context.set_tensor_address(name, int(self._gpu_outputs[name].data_ptr()))

    def _ensure_thread_cuda_device(self) -> None:
        tid = threading.get_ident()
        if tid not in self._bound_threads:
            self._torch.cuda.set_device(0)
            self._bound_threads.add(tid)

    def run_numpy(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            self._ensure_thread_cuda_device()
            with self._torch.cuda.stream(self.stream):
                for name in self.input_names:
                    arr = np.ascontiguousarray(inputs[name])
                    batch_size = arr.shape[0]
                    if batch_size > self.max_batch_size:
                        raise ValueError(
                            f"Batch size {batch_size} exceeds pre-allocated max_batch_size={self.max_batch_size}."
                        )
                    host_view = self._host_inputs[name][:batch_size]
                    np.copyto(host_view.numpy(), arr)
                    self._gpu_inputs[name][:batch_size].copy_(host_view, non_blocking=True)
                    self.context.set_input_shape(name, tuple(arr.shape))
                    self.context.set_tensor_address(
                        name, int(self._gpu_inputs[name].data_ptr())
                    )

                for name in self.output_names:
                    self.context.set_tensor_address(
                        name, int(self._gpu_outputs[name].data_ptr())
                    )

                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT execute_async_v3 failed")

                output_batches: dict[str, int] = {}
                for name in self.output_names:
                    out_shape = tuple(self.context.get_tensor_shape(name))
                    out_b = out_shape[0]
                    self._host_outputs[name][:out_b].copy_(
                        self._gpu_outputs[name][:out_b], non_blocking=True
                    )
                    output_batches[name] = out_b

                self.stream.synchronize()

            return {
                name: self._host_outputs[name][: output_batches[name]].numpy().copy()
                for name in self.output_names
            }

    def close(self) -> None:
        with self._lock:
            self._gpu_inputs.clear()
            self._host_inputs.clear()
            self._gpu_outputs.clear()
            self._host_outputs.clear()
            if hasattr(self, "context"):
                del self.context
            if hasattr(self, "engine"):
                del self.engine
            if hasattr(self, "runtime"):
                del self.runtime
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()


class OpenVINORunner:
    """Thread-safe OpenVINO CPU inference runner."""

    def __init__(self, model_path: Path, device: str = "CPU") -> None:
        xml_path = self._resolve_xml(model_path)
        self.core = ov.Core()
        self.compiled = self.core.compile_model(str(xml_path), device)
        self.infer_request = self.compiled.create_infer_request()
        self._lock = threading.Lock()

        self.input_names = [
            self._port_name(inp, f"input_{i}")
            for i, inp in enumerate(self.compiled.inputs)
        ]
        self.output_names = [
            self._port_name(out, f"output_{i}")
            for i, out in enumerate(self.compiled.outputs)
        ]

    @staticmethod
    def _port_name(port, fallback: str) -> str:
        names = port.get_names()
        return next(iter(names)) if names else fallback

    @staticmethod
    def _resolve_xml(model_path: Path) -> Path:
        if model_path.is_file():
            return model_path
        if model_path.is_dir():
            xml_files = sorted(model_path.glob("*.xml"))
            if xml_files:
                return xml_files[0]
        raise FileNotFoundError(f"No OpenVINO .xml model found at: {model_path}")

    def run_numpy(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            feed = {
                inp: inputs[name]
                for inp, name in zip(self.compiled.inputs, self.input_names)
            }
            raw_outputs = self.infer_request.infer(feed)
            return {
                name: np.array(raw_outputs[out], copy=True)
                for name, out in zip(self.output_names, self.compiled.outputs)
            }

    def close(self) -> None:
        with self._lock:
            if hasattr(self, "infer_request"):
                del self.infer_request
            if hasattr(self, "compiled"):
                del self.compiled
            gc.collect()


def create_runner(
    backend: BackendType,
    trt_engine_path: Path,
    ov_model_path: Path,
    max_batch_size: int = 8,
) -> TensorRTRunner | OpenVINORunner:
    """Instantiate the requested inference runner backend."""
    if backend == "tensorrt":
        return TensorRTRunner(trt_engine_path, max_batch_size=max_batch_size)
    if backend == "openvino":
        return OpenVINORunner(ov_model_path, device="CPU")
    raise ValueError(f"Unsupported backend '{backend}'. Expected 'tensorrt' or 'openvino'.")


class BaseInferenceEngine(ABC):
    """Abstract base class for OptiServe inference engines."""

    def __init__(self, backend: BackendType) -> None:
        if backend not in ("tensorrt", "openvino"):
            raise ValueError(
                f"Unsupported backend '{backend}'. Expected 'tensorrt' or 'openvino'."
            )
        self.backend: BackendType = backend

    @abstractmethod
    def predict_batch(self, items: list[Any]) -> dict[str, Any]:
        """Run end-to-end batched inference and return predictions + stage timings."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying runtime resources."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
