import gc
import shutil
import sys
from pathlib import Path
from typing import Any

import transformers.utils as tu
import transformers.utils.import_utils as iu

# Skip optional torchaudio if its global CUDA build mismatches PyTorch.
tu.is_torchaudio_available = iu.is_torchaudio_available = lambda: False

import numpy as np
import onnxruntime as ort
import openvino as ov
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import save_benchmark_json


DISTILBERT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
DISTILBERT_ONNX_PATH = Path("models/distilbert.onnx")
DISTILBERT_OV_INT8_XML = Path("models/openvino/distilbert_int8/openvino_model.xml")

YOLO_PT_PATH = Path("yolov8s.pt")
YOLO_ONNX_PATH = Path("models/yolov8s.onnx")
YOLO_OV_FP16_META = Path("models/openvino/yolov8s_fp16/metadata.yaml")
YOLO_OV_INT8_DIR = Path("models/openvino/yolov8s_int8")
YOLO_OV_INT8_XML = YOLO_OV_INT8_DIR / "yolov8s.xml"

RETENTION_THRESHOLD = 0.01  # 1.0% max allowed accuracy / mAP drop


def _ensure_yolo_ov_metadata() -> None:
    """Ensure Ultralytics metadata.yaml exists in models/openvino/yolov8s_int8."""
    target_meta = YOLO_OV_INT8_DIR / "metadata.yaml"
    if not target_meta.exists() and YOLO_OV_FP16_META.exists():
        text = YOLO_OV_FP16_META.read_text(encoding="utf-8")
        text = text.replace("quantize: 16", "quantize: int8")
        target_meta.write_text(text, encoding="utf-8")


def _batched_slices(total: int, batch_size: int):
    for start in range(0, total, batch_size):
        yield slice(start, min(start + batch_size, total))


def evaluate_distilbert_sst2(
    seq_len: int = 128,
    batch_size: int = 32,
) -> dict[str, Any]:
    print("Loading GLUE SST-2 validation split...")
    dataset = load_dataset("nyu-mll/glue", "sst2", split="validation")
    sentences = list(dataset["sentence"])
    labels = np.array(dataset["label"], dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_NAME)
    encoded = tokenizer(
        sentences,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    input_ids_all = encoded["input_ids"].astype(np.int64)
    attention_mask_all = encoded["attention_mask"].astype(np.int64)
    num_samples = len(labels)
    print(f"Tokenized {num_samples} SST-2 validation samples (seq_len={seq_len}).")

    results: dict[str, Any] = {}

    # 1. PyTorch FP32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model = (
        AutoModelForSequenceClassification.from_pretrained(DISTILBERT_MODEL_NAME)
        .to(device=device, dtype=torch.float32)
        .eval()
    )
    pt_preds: list[np.ndarray] = []
    with torch.inference_mode():
        for sl in _batched_slices(num_samples, batch_size):
            ids_t = torch.from_numpy(input_ids_all[sl]).to(device)
            mask_t = torch.from_numpy(attention_mask_all[sl]).to(device)
            logits = pt_model(input_ids=ids_t, attention_mask=mask_t).logits
            pt_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    pt_y_pred = np.concatenate(pt_preds)
    results["pytorch_fp32"] = {
        "device": str(device),
        "accuracy": round(float(accuracy_score(labels, pt_y_pred)), 6),
        "f1_score": round(float(f1_score(labels, pt_y_pred)), 6),
    }
    del pt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # 2. ONNX Runtime FP32
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers: list[Any] = [("CUDAExecutionProvider", {"use_tf32": 0})]
        ort_device = "CUDAExecutionProvider (fp32)"
    else:
        providers = ["CPUExecutionProvider"]
        ort_device = "CPUExecutionProvider"

    ort_session = ort.InferenceSession(
        str(DISTILBERT_ONNX_PATH), sess_options=sess_options, providers=providers
    )
    ort_preds: list[np.ndarray] = []
    for sl in _batched_slices(num_samples, batch_size):
        logits = ort_session.run(
            ["logits"],
            {
                "input_ids": input_ids_all[sl],
                "attention_mask": attention_mask_all[sl],
            },
        )[0]
        ort_preds.append(np.argmax(logits, axis=-1))
    ort_y_pred = np.concatenate(ort_preds)
    results["onnx_fp32"] = {
        "provider": ort_device,
        "accuracy": round(float(accuracy_score(labels, ort_y_pred)), 6),
        "f1_score": round(float(f1_score(labels, ort_y_pred)), 6),
    }
    del ort_session
    gc.collect()

    # 3. OpenVINO INT8
    core = ov.Core()
    compiled_ov = core.compile_model(str(DISTILBERT_OV_INT8_XML), "CPU")
    infer_request = compiled_ov.create_infer_request()
    ov_preds: list[np.ndarray] = []
    for sl in _batched_slices(num_samples, batch_size):
        outputs = infer_request.infer(
            {
                "input_ids": input_ids_all[sl],
                "attention_mask": attention_mask_all[sl],
            }
        )
        logits = next(iter(outputs.values()))
        ov_preds.append(np.argmax(logits, axis=-1))
    ov_y_pred = np.concatenate(ov_preds)
    results["openvino_int8"] = {
        "device": "CPU",
        "accuracy": round(float(accuracy_score(labels, ov_y_pred)), 6),
        "f1_score": round(float(f1_score(labels, ov_y_pred)), 6),
    }
    del infer_request, compiled_ov
    gc.collect()

    acc_drop = results["pytorch_fp32"]["accuracy"] - results["openvino_int8"]["accuracy"]
    f1_drop = results["pytorch_fp32"]["f1_score"] - results["openvino_int8"]["f1_score"]
    results["int8_drop_vs_pytorch"] = {
        "accuracy_drop": round(float(acc_drop), 6),
        "f1_drop": round(float(f1_drop), 6),
        "threshold": RETENTION_THRESHOLD,
        "passed": bool(acc_drop <= RETENTION_THRESHOLD),
    }
    results["num_samples"] = num_samples
    results["seq_len"] = seq_len
    return results


def evaluate_yolov8_coco128(
    img_size: int = 640,
    batch_size: int = 8,
) -> dict[str, Any]:
    _ensure_yolo_ov_metadata()
    if not YOLO_OV_INT8_XML.exists():
        raise FileNotFoundError(f"Missing OpenVINO INT8 model: {YOLO_OV_INT8_XML}")

    # Ultralytics AutoBackend._model_type() requires the directory name to contain "_openvino_model".
    ov_val_dir = YOLO_OV_INT8_DIR.parent / "_tmp_yolov8s_int8_openvino_model"
    if ov_val_dir.exists():
        shutil.rmtree(ov_val_dir)
    shutil.copytree(YOLO_OV_INT8_DIR, ov_val_dir)

    pt_device = 0 if torch.cuda.is_available() else "cpu"
    backends = [
        ("pytorch_fp32", str(YOLO_PT_PATH), pt_device),
        ("onnx_fp32", str(YOLO_ONNX_PATH), pt_device),
        ("openvino_int8", str(ov_val_dir), "cpu"),
    ]

    results: dict[str, Any] = {}
    try:
        for key, model_path, dev in backends:
            print(f"Validating YOLOv8s ({key}) on coco128.yaml (device={dev})...")
            yolo = YOLO(model_path, task="detect")
            metrics = yolo.val(
                data="coco128.yaml",
                imgsz=img_size,
                batch=batch_size,
                device=dev,
                plots=False,
                verbose=False,
            )
            results[key] = {
                "model_path": str(YOLO_OV_INT8_DIR) if key == "openvino_int8" else model_path,
                "device": str(dev),
                "mAP50": round(float(metrics.box.map50), 6),
                "mAP50_95": round(float(metrics.box.map), 6),
            }
            del yolo
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    finally:
        if ov_val_dir.exists():
            shutil.rmtree(ov_val_dir, ignore_errors=True)

    map50_drop = results["pytorch_fp32"]["mAP50"] - results["openvino_int8"]["mAP50"]
    map50_95_drop = (
        results["pytorch_fp32"]["mAP50_95"] - results["openvino_int8"]["mAP50_95"]
    )
    results["int8_drop_vs_pytorch"] = {
        "mAP50_drop": round(float(map50_drop), 6),
        "mAP50_95_drop": round(float(map50_95_drop), 6),
        "threshold": RETENTION_THRESHOLD,
        "passed": bool(map50_drop <= RETENTION_THRESHOLD and map50_95_drop <= RETENTION_THRESHOLD),
    }
    results["dataset"] = "coco128.yaml"
    results["imgsz"] = img_size
    return results


def print_summary_tables(distilbert_res: dict[str, Any], yolo_res: dict[str, Any]) -> None:
    print("\n=== DistilBERT Accuracy Retention (GLUE SST-2 validation, n="
          f"{distilbert_res['num_samples']}) ===")
    d_header = f"{'Backend':<16} | {'Accuracy':>10} | {'F1 Score':>10} | {'Drop vs PyTorch':>16} | {'Gate (<=1.0%)':>13}"
    print(d_header)
    print("-" * len(d_header))
    for label, key in (
        ("PyTorch FP32", "pytorch_fp32"),
        ("ONNX FP32", "onnx_fp32"),
        ("OpenVINO INT8", "openvino_int8"),
    ):
        row = distilbert_res[key]
        if key == "openvino_int8":
            drop_str = f"{distilbert_res['int8_drop_vs_pytorch']['accuracy_drop']:+.4f}"
            gate_str = "PASS" if distilbert_res["int8_drop_vs_pytorch"]["passed"] else "FAIL"
        else:
            drop_str = "-"
            gate_str = "-"
        print(
            f"{label:<16} | {row['accuracy']:>10.4f} | {row['f1_score']:>10.4f} | "
            f"{drop_str:>16} | {gate_str:>13}"
        )

    print("\n=== YOLOv8s Accuracy Retention (COCO128 val, imgsz=640) ===")
    y_header = (
        f"{'Backend':<16} | {'mAP50':>10} | {'mAP50-95':>10} | "
        f"{'mAP50 Drop':>11} | {'mAP50-95 Drop':>13} | {'Gate (<=1.0%)':>13}"
    )
    print(y_header)
    print("-" * len(y_header))
    for label, key in (
        ("PyTorch FP32", "pytorch_fp32"),
        ("ONNX FP32", "onnx_fp32"),
        ("OpenVINO INT8", "openvino_int8"),
    ):
        row = yolo_res[key]
        if key == "openvino_int8":
            d50 = f"{yolo_res['int8_drop_vs_pytorch']['mAP50_drop']:+.4f}"
            d50_95 = f"{yolo_res['int8_drop_vs_pytorch']['mAP50_95_drop']:+.4f}"
            gate_str = "PASS" if yolo_res["int8_drop_vs_pytorch"]["passed"] else "FAIL"
        else:
            d50 = "-"
            d50_95 = "-"
            gate_str = "-"
        print(
            f"{label:<16} | {row['mAP50']:>10.4f} | {row['mAP50_95']:>10.4f} | "
            f"{d50:>11} | {d50_95:>13} | {gate_str:>13}"
        )


def main() -> None:
    distilbert_res = evaluate_distilbert_sst2()
    yolo_res = evaluate_yolov8_coco128()

    print_summary_tables(distilbert_res, yolo_res)

    payload = {
        "retention_threshold": RETENTION_THRESHOLD,
        "distilbert_sst2": distilbert_res,
        "yolov8s_coco128": yolo_res,
        "overall_gate_passed": bool(
            distilbert_res["int8_drop_vs_pytorch"]["passed"]
            and yolo_res["int8_drop_vs_pytorch"]["passed"]
        ),
    }
    saved = save_benchmark_json("results/accuracy_eval.json", payload)
    print(f"\nSaved accuracy evaluation results to {saved}")


if __name__ == "__main__":
    main()
