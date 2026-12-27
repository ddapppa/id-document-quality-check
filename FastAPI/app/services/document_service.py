"""Menjembatani API dengan model. Foto hanya diproses di memori dan tidak pernah disimpan."""
import base64
import io
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import Settings
from app.core.exceptions import InvalidImageError
from app.schemas.check import CheckResponse, Problem
from src import config
from src.inference import OnnxDetector, OnnxQuality, check_document
from src.passport import OnnxTextReader, read_passport

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MESSAGES = {
    "cut_off": "Dokumen terpotong. Mundurkan HP sampai keempat sudutnya terlihat.",
    "blur": "Foto buram. Tahan HP dengan stabil dan tunggu sampai fokus.",
    "glare": "Ada pantulan cahaya. Ubah sudut HP atau jauhi lampu.",
    "dark": "Foto terlalu gelap. Pindah ke tempat yang lebih terang.",
    "overexposed": "Foto terlalu terang. Jauhkan dokumen dari cahaya langsung.",
}


def read_photo(data: bytes, settings: Settings) -> np.ndarray:
    """Baca foto unggahan sebagai RGB tegak. Ukurannya diperiksa sebelum isinya dibuka."""
    try:
        with Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS) as image:
            if image.width * image.height > settings.max_megapixels * 1e6:
                raise InvalidImageError(f"Foto terlalu besar. Batasnya {settings.max_megapixels} megapiksel.", 413)
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError("File ini tidak bisa dibaca sebagai foto JPEG, PNG, atau WebP.") from error


class DocumentService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.limits = json.loads((settings.model_dir / "settings.json").read_text(encoding="utf-8"))
        self.detector = OnnxDetector(settings.model_dir / "detector.onnx", settings.threads)
        self.quality = OnnxQuality(settings.model_dir / "quality.onnx", settings.threads)
        self.reader = OnnxTextReader(settings.model_dir / "text_reader.onnx", settings.threads)

    def check(self, data: bytes) -> CheckResponse:
        start = time.perf_counter()
        photo = read_photo(data, self.settings)
        size = (photo.shape[1], photo.shape[0])
        report = check_document(photo, self.detector, self.quality, self.limits["minimum_confidence"])
        if report is None:
            return CheckResponse(document_found=False, accepted=False, image_size=size, milliseconds=(time.perf_counter() - start) * 1000,
                                 messages=["Dokumen tidak ditemukan. Letakkan dokumen di tengah foto."])
        scores = {"cut_off": (report.lost_percent, config.CUT_OFF_FROM_PERCENT)}
        scores |= {name: (score, self.limits["quality_thresholds"][name]) for name, score in report.scores.items()}
        problems = [Problem(name=name, score=round(score, 4), limit=limit, detected=score > limit) for name, (score, limit) in scores.items()]
        found = [problem.name for problem in problems if problem.detected]
        encoded = cv2.imencode(".jpg", cv2.cvtColor(report.document, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        return CheckResponse(
            document_found=True, accepted=not found, messages=[MESSAGES[name] for name in found] or ["Foto layak dipakai."],
            confidence=round(report.confidence, 4), corners=[(round(float(x), 1), round(float(y), 1)) for x, y in report.quad],
            passport=None if found else read_passport(photo, report.quad, self.reader),
            problems=problems, document_image=base64.b64encode(encoded.tobytes()).decode("ascii"), image_size=size,
            milliseconds=(time.perf_counter() - start) * 1000)
