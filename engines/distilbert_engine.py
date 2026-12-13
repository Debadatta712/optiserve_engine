import time
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

from .base import BackendType, BaseInferenceEngine, create_runner


class DistilBertEngine(BaseInferenceEngine):
    """DistilBERT SST-2 sentiment engine supporting TensorRT FP16 and OpenVINO INT8."""

    LABELS = ("NEGATIVE", "POSITIVE")

    def __init__(
        self,
        backend: BackendType = "tensorrt",
        max_length: int = 128,
        max_batch_size: int = 8,
        model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
        trt_path: str | Path = "models/tensorrt/distilbert_fp16.engine",
        ov_path: str | Path = "models/openvino/distilbert_int8",
    ) -> None:
        super().__init__(backend)
        self.max_length = max_length
        self.max_batch_size = max_batch_size

        ov_dir = Path(ov_path)
        tokenizer_src = (
            str(ov_dir)
            if (ov_dir / "tokenizer_config.json").exists()
            else model_name
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_src, local_files_only=True
            )
        except OSError:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.runner = create_runner(
            backend, Path(trt_path), ov_dir, max_batch_size=max_batch_size
        )
        self.output_name = self.runner.output_names[0]

    def _preprocess(self, texts: list[str]) -> dict[str, np.ndarray]:
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="np",
        )
        return {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }

    def _postprocess(self, logits: np.ndarray) -> list[dict[str, Any]]:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

        results: list[dict[str, Any]] = []
        for row in probs:
            pred_id = int(np.argmax(row))
            results.append(
                {
                    "label": self.LABELS[pred_id],
                    "confidence": round(float(row[pred_id]), 4),
                    "scores": {
                        self.LABELS[0]: round(float(row[0]), 4),
                        self.LABELS[1]: round(float(row[1]), 4),
                    },
                }
            )
        return results

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        if not texts:
            raise ValueError("texts batch must not be empty.")
        if self.backend == "tensorrt" and len(texts) > self.max_batch_size:
            raise ValueError(
                f"Batch size {len(texts)} exceeds TensorRT max profile ({self.max_batch_size})."
            )

        t0 = time.perf_counter()
        feeds = self._preprocess(texts)
        t1 = time.perf_counter()

        outputs = self.runner.run_numpy(feeds)
        logits = outputs[self.output_name]
        t2 = time.perf_counter()

        predictions = self._postprocess(logits)
        t3 = time.perf_counter()

        preprocess_ms = (t1 - t0) * 1000.0
        inference_ms = (t2 - t1) * 1000.0
        postprocess_ms = (t3 - t2) * 1000.0
        return {
            "backend": self.backend,
            "batch_size": len(texts),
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
