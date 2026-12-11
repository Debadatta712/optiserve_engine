import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import transformers.utils as tu
import transformers.utils.import_utils as iu

# Skip optional torchaudio if its global CUDA build mismatches PyTorch.
tu.is_torchaudio_available = iu.is_torchaudio_available = lambda: False

import cv2
import nncf
import numpy as np
import openvino as ov
import psutil
from datasets import load_dataset
from optimum.intel.openvino import (
    OVConfig,
    OVModelForSequenceClassification,
    OVQuantizationConfig,
    OVQuantizer,
)
from transformers import AutoTokenizer
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import compute_latency_stats, save_benchmark_json


COCO128_IMAGES_DIR = Path("datasets/coco128/images/train2017")


def _load_yolo_calibration_samples(
    images_dir: Path = COCO128_IMAGES_DIR,
    img_size: int = 640,
) -> list[np.ndarray]:
    if not images_dir.exists():
        raise FileNotFoundError(
            f"COCO128 calibration images not found at {images_dir}. "
            "Run Ultralytics coco128 dataset check first."
        )
    image_paths = sorted(images_dir.glob("*.jpg"))
    if not image_paths:
        raise RuntimeError(f"No .jpg images found in {images_dir}")

    letterbox = LetterBox(new_shape=(img_size, img_size), auto=False)
    samples: list[np.ndarray] = []
    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read calibration image: {img_path}")
        img_lb = letterbox(image=img_bgr)
        img_chw = img_lb[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        tensor = np.ascontiguousarray(img_chw, dtype=np.float32) / 255.0
        samples.append(tensor[None, ...])
    return samples


def export_yolov8_openvino(
    weights: str = "yolov8s.pt",
    base_dir: Path = Path("models/openvino"),
    img_size: int = 640,
) -> dict[str, Path]:
    fp16_dir = base_dir / "yolov8s_fp16"
    int8_dir = base_dir / "yolov8s_int8"
    fp32_tmp_dir = base_dir / "_yolov8s_fp32_tmp"

    for d in (fp16_dir, int8_dir, fp32_tmp_dir):
        if d.exists():
            shutil.rmtree(d)

    yolo = YOLO(weights)

    # Export FP16 OpenVINO IR
    exported_fp16 = Path(
        yolo.export(format="openvino", imgsz=img_size, half=True, dynamic=True)
    )
    shutil.move(str(exported_fp16), str(fp16_dir))
    fp16_xml = fp16_dir / "yolov8s.xml"
    print(f"Exported YOLOv8s OpenVINO FP16 -> {fp16_xml}")

    # Export FP32 OpenVINO IR temporarily for NNCF INT8 calibration
    exported_fp32 = Path(
        yolo.export(format="openvino", imgsz=img_size, half=False, dynamic=True)
    )
    shutil.move(str(exported_fp32), str(fp32_tmp_dir))
    fp32_xml = fp32_tmp_dir / "yolov8s.xml"

    core = ov.Core()
    ov_fp32_model = core.read_model(str(fp32_xml))
    input_name = ov_fp32_model.inputs[0].get_any_name()

    calib_samples = _load_yolo_calibration_samples(img_size=img_size)
    print(f"Loaded {len(calib_samples)} real COCO128 images for YOLOv8s INT8 calibration.")
    calib_dataset = nncf.Dataset(
        calib_samples, lambda sample: {input_name: sample}
    )

    # Keep the Detect head decode (DFL + Sigmoid + box/score concat) in float so one
    # INT8 scale does not clip [0..640] box coordinates and [0..1] class scores together.
    ignored_scope = nncf.IgnoredScope(
        names=[
            op.get_friendly_name()
            for op in ov_fp32_model.get_ordered_ops()
            if op.get_type_name() == "Sigmoid"
            or op.get_friendly_name().startswith(
                ("__module.model.22/", "__module.model.22.dfl")
            )
            or (
                not op.get_friendly_name().startswith("__module.")
                and op.get_type_name() not in {"Parameter", "Constant", "Result"}
            )
        ]
    )

    quantized_model = nncf.quantize(
        ov_fp32_model,
        calib_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_samples),
        ignored_scope=ignored_scope,
    )
    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_xml = int8_dir / "yolov8s.xml"
    ov.save_model(quantized_model, str(int8_xml))

    src_meta = fp32_tmp_dir / "metadata.yaml"
    if src_meta.exists():
        meta_text = src_meta.read_text(encoding="utf-8")
        (int8_dir / "metadata.yaml").write_text(meta_text, encoding="utf-8")

    shutil.rmtree(fp32_tmp_dir, ignore_errors=True)
    print(f"Exported YOLOv8s OpenVINO INT8 (NNCF) -> {int8_xml}")

    return {"fp16": fp16_xml, "int8": int8_xml}


def export_distilbert_openvino(
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    base_dir: Path = Path("models/openvino"),
    seq_len: int = 128,
    num_calib_samples: int = 256,
) -> dict[str, Path]:
    fp16_dir = base_dir / "distilbert_fp16"
    int8_dir = base_dir / "distilbert_int8"

    for d in (fp16_dir, int8_dir):
        if d.exists():
            shutil.rmtree(d)

    # Export FP16 via optimum-intel
    ov_fp16 = OVModelForSequenceClassification.from_pretrained(
        model_name,
        export=True,
        local_files_only=True,
        compile=False,
    )
    ov_fp16.half()
    ov_fp16.save_pretrained(str(fp16_dir))
    fp16_xml = fp16_dir / "openvino_model.xml"
    print(f"Exported DistilBERT OpenVINO FP16 -> {fp16_xml}")
    del ov_fp16
    gc.collect()

    # Export FP32 base and apply static INT8 quantization via OVQuantizer + NNCF
    ov_fp32 = OVModelForSequenceClassification.from_pretrained(
        model_name,
        export=True,
        local_files_only=True,
        compile=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    sst2_train = load_dataset("nyu-mll/glue", "sst2", split="train")
    calib_texts = list(
        sst2_train.shuffle(seed=42).select(range(num_calib_samples))["sentence"]
    )
    print(f"Loaded {len(calib_texts)} real SST-2 train samples for DistilBERT INT8 calibration.")

    encoded = [
        tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        for text in calib_texts
    ]
    calib_dataset = nncf.Dataset(
        encoded,
        lambda item: {
            "input_ids": item["input_ids"].astype(np.int64),
            "attention_mask": item["attention_mask"].astype(np.int64),
        },
    )

    quantizer = OVQuantizer.from_pretrained(ov_fp32)
    ov_quant_config = OVConfig(
        quantization_config=OVQuantizationConfig(
            bits=8,
            model_type="transformer",
            num_samples=num_calib_samples,
        )
    )
    quantizer.quantize(
        calibration_dataset=calib_dataset,
        ov_config=ov_quant_config,
        save_directory=str(int8_dir),
    )
    int8_xml = int8_dir / "openvino_model.xml"
    print(f"Exported DistilBERT OpenVINO INT8 (optimum-intel) -> {int8_xml}")
    del ov_fp32, quantizer
    gc.collect()

    return {"fp16": fp16_xml, "int8": int8_xml}


def benchmark_openvino_cpu(
    core: ov.Core,
    model_label: str,
    xml_path: Path,
    input_builder,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup_iters: int = 20,
    bench_iters: int = 100,
    unit_label: str = "samples/s",
) -> list[dict[str, float | int]]:
    compiled = core.compile_model(str(xml_path), "CPU")
    infer_request = compiled.create_infer_request()
    proc = psutil.Process()

    print(f"\n=== {model_label} | OpenVINO CPU ===")
    header = (
        f"{'Batch':>5} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | "
        f"{'p99 (ms)':>9} | {f'Throughput ({unit_label})':>20} | {'Peak RSS (MB)':>13}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, float | int]] = []
    for batch_size in batch_sizes:
        feeds = input_builder(compiled, batch_size)

        for _ in range(warmup_iters):
            infer_request.infer(feeds)

        peak_rss_mb = proc.memory_info().rss / (1024 ** 2)
        latencies_ms: list[float] = []

        for _ in range(bench_iters):
            start = time.perf_counter()
            infer_request.infer(feeds)
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

            rss_mb = proc.memory_info().rss / (1024 ** 2)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb

        stats = compute_latency_stats(latencies_ms, batch_size)
        stats["peak_rss_mb"] = round(peak_rss_mb, 4)
        rows.append(stats)

        print(
            f"{stats['batch_size']:>5} | {stats['p50_ms']:>9.2f} | "
            f"{stats['p95_ms']:>9.2f} | {stats['p99_ms']:>9.2f} | "
            f"{stats['throughput']:>20.2f} | {stats['peak_rss_mb']:>13.2f}"
        )

    del infer_request, compiled
    gc.collect()
    return rows


def main() -> None:
    base_dir = Path("models/openvino")
    base_dir.mkdir(parents=True, exist_ok=True)

    yolo_models = export_yolov8_openvino(base_dir=base_dir)
    bert_models = export_distilbert_openvino(base_dir=base_dir)

    core = ov.Core()
    rng = np.random.default_rng(123)

    def yolo_inputs(compiled: ov.CompiledModel, batch_size: int) -> dict[str, np.ndarray]:
        inp_name = compiled.inputs[0].get_any_name()
        return {inp_name: rng.random((batch_size, 3, 640, 640), dtype=np.float32)}

    def bert_inputs(_compiled: ov.CompiledModel, batch_size: int) -> dict[str, np.ndarray]:
        return {
            "input_ids": rng.integers(0, 30522, size=(batch_size, 128), dtype=np.int64),
            "attention_mask": np.ones((batch_size, 128), dtype=np.int64),
        }

    payload: dict[str, Any] = {
        "openvino_version": ov.__version__,
        "nncf_version": nncf.__version__,
        "device": "CPU",
        "warmup_iters": 20,
        "bench_iters": 100,
        "benchmarks": {
            "yolov8s": {},
            "distilbert": {},
        },
    }

    for precision in ("fp16", "int8"):
        payload["benchmarks"]["yolov8s"][precision] = benchmark_openvino_cpu(
            core=core,
            model_label=f"YOLOv8s (640x640 {precision.upper()})",
            xml_path=yolo_models[precision],
            input_builder=yolo_inputs,
            unit_label="img/s",
        )

    for precision in ("fp16", "int8"):
        payload["benchmarks"]["distilbert"][precision] = benchmark_openvino_cpu(
            core=core,
            model_label=f"DistilBERT (seq_len=128 {precision.upper()})",
            xml_path=bert_models[precision],
            input_builder=bert_inputs,
            unit_label="seq/s",
        )

    saved_path = save_benchmark_json("results/openvino_benchmarks.json", payload)
    print(f"\nSaved OpenVINO benchmarks to {saved_path}")


if __name__ == "__main__":
    main()
