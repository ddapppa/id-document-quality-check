"""Setelan API. Nilainya bisa diganti lewat environment variable tanpa mengubah kode."""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    app_name: str = "ID Document Quality Check"
    app_version: str = "1.0.0"
    model_dir: Path = Path(os.getenv("MODEL_DIR", APP_DIR / "ml"))  # detector.onnx, quality.onnx, dan settings.json
    threads: int = int(os.getenv("MODEL_THREADS", "0"))          # 0 berarti semua inti CPU
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "15"))
    max_megapixels: int = int(os.getenv("MAX_MEGAPIXELS", "50"))


@lru_cache
def get_settings() -> Settings:
    return Settings()
