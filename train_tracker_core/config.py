"""Environment and runtime configuration for Train Tracker AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

COCO_TRAIN_CLASS_ID = 6
DEFAULT_MODEL = "yolo26n.pt"
DEFAULT_SOURCE = str(BASE_DIR / "test.mp4")
DEFAULT_TRACKER = "bytetrack.yaml"
DEFAULT_RAPIDAPI_HOST = "irctc1.p.rapidapi.com"


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration loaded from environment variables."""

    rapidapi_key: str
    rapidapi_host: str = DEFAULT_RAPIDAPI_HOST
    yolo_model: str = DEFAULT_MODEL
    yolo_confidence: float = 0.25
    default_source: str = DEFAULT_SOURCE
    banner_image_path: Path = ASSETS_DIR / "rail-banner.jpg"

    @property
    def has_api_key(self) -> bool:
        key = self.rapidapi_key.strip()
        return bool(key) and key != "your_rapidapi_key_here"


def load_config(env_path: Path | None = None) -> AppConfig:
    """Load configuration from `.env` and process environment."""
    target_env = env_path or (BASE_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    raw_conf = os.getenv("YOLO_CONFIDENCE", "0.25").strip()
    try:
        confidence = max(0.05, min(0.95, float(raw_conf)))
    except ValueError:
        confidence = 0.25

    return AppConfig(
        rapidapi_key=os.getenv("RAPIDAPI_KEY", "").strip(),
        rapidapi_host=os.getenv("RAPIDAPI_HOST", DEFAULT_RAPIDAPI_HOST).strip()
        or DEFAULT_RAPIDAPI_HOST,
        yolo_model=os.getenv("YOLO_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        yolo_confidence=confidence,
    )
