"""Menemukan dokumen dengan YOLO pose yang sudah dilatih."""
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src import config

PADDING_COLOR = (114, 114, 114)


@dataclass(frozen=True)
class Detection:
    quad: np.ndarray    # empat sudut dalam koordinat foto asli, urut dari kiri atas dokumen
    confidence: float


def add_padding(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Beri bingkai kosong, sehingga sudut yang sedikit di luar foto tetap bisa ditebak."""
    pad = round(config.PADDING_SHARE * max(image.shape[:2]))
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=PADDING_COLOR), pad


class DocumentDetector:
    def __init__(self, weights: Path, image_size: int = 640, device: str = "cpu") -> None:
        # Harus diatur sebelum import: setelan disimpan di dalam proyek, dan paket tidak dipasang otomatis.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config.ROOT / "runs"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        self.model, self.image_size, self.device = YOLO(weights, task="pose"), image_size, device

    def find(self, image: np.ndarray, minimum_confidence: float = 0.05) -> Detection | None:
        """Dokumen dengan keyakinan tertinggi pada gambar RGB, atau None."""
        framed, pad = add_padding(image)
        bgr = np.ascontiguousarray(framed[..., ::-1])  # Ultralytics menganggap array numpy berurutan BGR
        result = self.model.predict(bgr, imgsz=self.image_size, conf=minimum_confidence, device=self.device, verbose=False)[0]
        if len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        return Detection(result.keypoints.xy[best].cpu().numpy() - pad, float(result.boxes.conf[best]))
