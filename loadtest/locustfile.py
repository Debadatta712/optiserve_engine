import random
from pathlib import Path

from locust import HttpUser, between, task


COCO128_DIR = Path("datasets/coco128/images/train2017")

SAMPLE_TEXTS = [
    "This movie was an absolute masterpiece with brilliant acting.",
    "Terrible experience from start to finish, completely broken.",
    "Heartwarming, funny, and genuinely uplifting story.",
    "Boring, repetitive, and a total waste of two hours.",
    "Remarkable cinematography and unforgettable music throughout.",
    "Awful pacing and wooden dialogue that ruined the plot.",
    "One of the best performances I have seen all year.",
    "Disappointing sequel with zero emotional payoff.",
]


def _load_sample_images(limit: int = 8) -> list[tuple[str, bytes]]:
    if not COCO128_DIR.exists():
        return []
    return [(p.name, p.read_bytes()) for p in sorted(COCO128_DIR.glob("*.jpg"))[:limit]]


_IMAGE_POOL = _load_sample_images(8)


class OptiServeUser(HttpUser):
    """Locust load-test user exercising /predict/sentiment and /predict/yolo."""

    wait_time = between(0.01, 0.05)

    @task(3)
    def predict_sentiment(self) -> None:
        text = random.choice(SAMPLE_TEXTS)
        self.client.post("/predict/sentiment", json={"text": text}, name="/predict/sentiment")

    @task(1)
    def predict_yolo(self) -> None:
        if not _IMAGE_POOL:
            return
        name, raw_bytes = random.choice(_IMAGE_POOL)
        self.client.post(
            "/predict/yolo",
            files={"file": (name, raw_bytes, "image/jpeg")},
            name="/predict/yolo",
        )
