import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from .base import BackendType, BaseInferenceEngine, create_runner


COCO_CLASSES_FALLBACK: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _load_coco_names(metadata_path: Path) -> dict[int, str]:
    if metadata_path.exists():
        data = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        names = data.get("names")
        if isinstance(names, dict) and names:
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list) and names:
            return {i: str(v) for i, v in enumerate(names)}
    return {i: name for i, name in enumerate(COCO_CLASSES_FALLBACK)}


def _to_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raise ValueError("Each image must be a PIL.Image.Image or 2D/3D numpy.ndarray.")


def _letterbox_rgb(
    img_rgb: np.ndarray,
    img_size: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Resize and pad RGB image to square (img_size, img_size), returning scale and pad."""
    orig_h, orig_w = img_rgb.shape[:2]
    ratio = min(img_size / orig_h, img_size / orig_w)
    new_w = int(round(orig_w * ratio))
    new_h = int(round(orig_h * ratio))

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb

    dw = (img_size - new_w) / 2.0
    dh = (img_size - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )
    return padded, ratio, left, top, orig_w, orig_h


def _batched_nms_numpy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thres: float,
) -> np.ndarray:
    """Class-aware Non-Maximum Suppression in pure NumPy, sorted by descending score."""
    if len(scores) == 0:
        return np.empty((0,), dtype=np.int64)

    max_coord = float(np.max(boxes_xyxy)) + 1.0
    offsets = class_ids.astype(np.float32) * max_coord
    shifted = boxes_xyxy.astype(np.float32) + offsets[:, None]

    x1 = shifted[:, 0]
    y1 = shifted[:, 1]
    x2 = shifted[:, 2]
    y2 = shifted[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(-scores, kind="mergesort")
    keep: list[int] = []

    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thres]

    return np.array(keep, dtype=np.int64)


class YoloEngine(BaseInferenceEngine):
    """YOLOv8s object detection engine supporting TensorRT FP16 and OpenVINO INT8."""

    def __init__(
        self,
        backend: BackendType = "tensorrt",
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        img_size: int = 640,
        max_batch_size: int = 8,
        trt_path: str | Path = "models/tensorrt/yolov8s_fp16.engine",
        ov_path: str | Path = "models/openvino/yolov8s_int8",
    ) -> None:
        super().__init__(backend)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.img_size = img_size
        self.max_batch_size = max_batch_size

        ov_dir = Path(ov_path)
        self.class_names = _load_coco_names(ov_dir / "metadata.yaml")
        self.runner = create_runner(
            backend, Path(trt_path), ov_dir, max_batch_size=max_batch_size
        )
        self.input_name = self.runner.input_names[0]
        self.output_name = self.runner.output_names[0]

    def _preprocess(
        self, images: list[np.ndarray | Image.Image]
    ) -> tuple[np.ndarray, list[tuple[float, int, int, int, int]]]:
        chw_tensors: list[np.ndarray] = []
        metas: list[tuple[float, int, int, int, int]] = []

        for img in images:
            rgb = _to_rgb_array(img)
            padded, ratio, pad_w, pad_h, orig_w, orig_h = _letterbox_rgb(
                rgb, img_size=self.img_size
            )
            chw = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32) / 255.0
            chw_tensors.append(chw)
            metas.append((ratio, pad_w, pad_h, orig_w, orig_h))

        batch_tensor = np.stack(chw_tensors, axis=0)
        return batch_tensor, metas

    def _postprocess(
        self,
        raw_output: np.ndarray,
        metas: list[tuple[float, int, int, int, int]],
    ) -> list[list[dict[str, Any]]]:
        all_detections: list[list[dict[str, Any]]] = []

        for i, (ratio, pad_w, pad_h, orig_w, orig_h) in enumerate(metas):
            pred = raw_output[i].T  # (8400, 84)
            cls_scores = pred[:, 4:]
            class_ids = np.argmax(cls_scores, axis=1)
            confidences = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

            keep = confidences >= self.conf_thres
            if not np.any(keep):
                all_detections.append([])
                continue

            boxes_xywh = pred[keep, :4]
            kept_scores = confidences[keep]
            kept_classes = class_ids[keep]

            # Convert (cx, cy, w, h) -> (x1, y1, x2, y2) in 640x640 letterbox coords
            half_w = boxes_xywh[:, 2] * 0.5
            half_h = boxes_xywh[:, 3] * 0.5
            boxes_xyxy = np.stack(
                [
                    boxes_xywh[:, 0] - half_w,
                    boxes_xywh[:, 1] - half_h,
                    boxes_xywh[:, 0] + half_w,
                    boxes_xywh[:, 1] + half_h,
                ],
                axis=1,
            )

            nms_idx = _batched_nms_numpy(
                boxes_xyxy, kept_scores, kept_classes, self.iou_thres
            )

            # Rescale to original image coordinates and clamp to [0, orig_w/orig_h]
            final_boxes = boxes_xyxy[nms_idx].copy()
            final_boxes[:, [0, 2]] = np.clip(
                (final_boxes[:, [0, 2]] - pad_w) / ratio, 0.0, float(orig_w)
            )
            final_boxes[:, [1, 3]] = np.clip(
                (final_boxes[:, [1, 3]] - pad_h) / ratio, 0.0, float(orig_h)
            )

            final_scores = kept_scores[nms_idx]
            final_classes = kept_classes[nms_idx]

            detections: list[dict[str, Any]] = []
            for box, score, cls_id in zip(final_boxes, final_scores, final_classes):
                cid = int(cls_id)
                detections.append(
                    {
                        "box": [round(float(v), 2) for v in box],
                        "confidence": round(float(score), 4),
                        "class_id": cid,
                        "class_name": self.class_names.get(cid, str(cid)),
                    }
                )
            all_detections.append(detections)

        return all_detections

    def predict_batch(
        self, images: list[np.ndarray | Image.Image]
    ) -> dict[str, Any]:
        if not images:
            raise ValueError("images batch must not be empty.")
        if self.backend == "tensorrt" and len(images) > self.max_batch_size:
            raise ValueError(
                f"Batch size {len(images)} exceeds TensorRT max profile ({self.max_batch_size})."
            )

        t0 = time.perf_counter()
        batch_tensor, metas = self._preprocess(images)
        t1 = time.perf_counter()

        outputs = self.runner.run_numpy({self.input_name: batch_tensor})
        raw_output = outputs[self.output_name]
        t2 = time.perf_counter()

        predictions = self._postprocess(raw_output, metas)
        t3 = time.perf_counter()

        preprocess_ms = (t1 - t0) * 1000.0
        inference_ms = (t2 - t1) * 1000.0
        postprocess_ms = (t3 - t2) * 1000.0
        return {
            "backend": self.backend,
            "batch_size": len(images),
            "predictions": predictions,
            "timings_ms": {
                "preprocess_ms": round(preprocess_ms, 3),
                "inference_ms": round(inference_ms, 3),
                "postprocess_ms": round(postprocess_ms, 3),
                "total_ms": round(preprocess_ms + inference_ms + postprocess_ms, 3),
            },
        }

    def close(self) -> None:
        self.runner.close()
