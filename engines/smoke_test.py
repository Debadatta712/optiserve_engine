import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines import DistilBertEngine, YoloEngine


COCO128_DIR = Path("datasets/coco128/images/train2017")

SAMPLE_TEXTS = [
    "This movie was an absolute masterpiece with brilliant acting and pacing.",
    "Terrible experience from start to finish, completely broken and frustrating.",
    "A heartwarming, funny, and genuinely uplifting story that kept me smiling.",
    "Boring, repetitive, and a total waste of two hours.",
]


def _load_sample_images(count: int = 4) -> tuple[list[Path], list]:
    paths = sorted(COCO128_DIR.glob("*.jpg"))[:count]
    if len(paths) < count:
        raise FileNotFoundError(
            f"Expected at least {count} images in {COCO128_DIR}, found {len(paths)}."
        )
    images = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to load image: {p}")
        images.append(img)
    return paths, images


def test_yolo_engines() -> None:
    paths, images = _load_sample_images(4)
    results_by_backend: dict[str, dict[int, list]] = {}

    for backend in ("tensorrt", "openvino"):
        print(f"\n=== YoloEngine ({backend}) ===")
        with YoloEngine(backend=backend) as engine:
            results_by_backend[backend] = {}
            for bs in (1, 4):
                res = engine.predict_batch(images[:bs])
                results_by_backend[backend][bs] = res["predictions"]
                t = res["timings_ms"]
                print(
                    f"[batch={bs}] preprocess={t['preprocess_ms']:.2f}ms | "
                    f"inference={t['inference_ms']:.2f}ms | "
                    f"postprocess={t['postprocess_ms']:.2f}ms | "
                    f"total={t['total_ms']:.2f}ms"
                )
                if bs == 4:
                    for p, img, dets in zip(paths, images, res["predictions"]):
                        h, w = img.shape[:2]
                        top_summary = [
                            f"{d['class_name']}({d['confidence']:.2f})@{d['box']}"
                            for d in dets[:3]
                        ]
                        print(
                            f"  {p.name} ({w}x{h}) -> {len(dets)} objs | top: {top_summary}"
                        )
                        for d in dets:
                            x1, y1, x2, y2 = d["box"]
                            assert 0.0 <= x1 <= x2 <= w, f"Box x out of bounds: {d['box']} vs {w}"
                            assert 0.0 <= y1 <= y2 <= h, f"Box y out of bounds: {d['box']} vs {h}"

    # Verify top-1 detected class matches between TensorRT FP16 and OpenVINO INT8
    for idx, p in enumerate(paths):
        trt_dets = results_by_backend["tensorrt"][4][idx]
        ov_dets = results_by_backend["openvino"][4][idx]
        trt_top = trt_dets[0]["class_name"] if trt_dets else None
        ov_top = ov_dets[0]["class_name"] if ov_dets else None
        print(f"[YOLO Parity] {p.name}: TRT top={trt_top} | OpenVINO top={ov_top}")
        assert trt_top == ov_top, f"Top class mismatch on {p.name}: {trt_top} != {ov_top}"


def test_distilbert_engines() -> None:
    results_by_backend: dict[str, dict[int, list]] = {}

    for backend in ("tensorrt", "openvino"):
        print(f"\n=== DistilBertEngine ({backend}) ===")
        with DistilBertEngine(backend=backend) as engine:
            results_by_backend[backend] = {}
            for bs in (1, 4):
                res = engine.predict_batch(SAMPLE_TEXTS[:bs])
                results_by_backend[backend][bs] = res["predictions"]
                t = res["timings_ms"]
                print(
                    f"[batch={bs}] preprocess={t['preprocess_ms']:.2f}ms | "
                    f"inference={t['inference_ms']:.2f}ms | "
                    f"postprocess={t['postprocess_ms']:.2f}ms | "
                    f"total={t['total_ms']:.2f}ms"
                )
                if bs == 4:
                    for text, pred in zip(SAMPLE_TEXTS, res["predictions"]):
                        print(
                            f"  [{pred['label']} {pred['confidence']:.4f}] {text[:55]}..."
                        )

    for idx, text in enumerate(SAMPLE_TEXTS):
        trt_label = results_by_backend["tensorrt"][4][idx]["label"]
        ov_label = results_by_backend["openvino"][4][idx]["label"]
        print(f"[DistilBERT Parity] sample {idx}: TRT={trt_label} | OpenVINO={ov_label}")
        assert trt_label == ov_label, f"Sentiment mismatch on sample {idx}: {trt_label} != {ov_label}"


def main() -> None:
    test_yolo_engines()
    test_distilbert_engines()
    print("\nAll smoke tests PASSED across TensorRT FP16 and OpenVINO INT8!")


if __name__ == "__main__":
    main()
