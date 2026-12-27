"""Model dalam format ONNX beserta alur lengkapnya: cari dokumen, luruskan, lalu nilai kualitas fotonya.

Hanya butuh onnxruntime, OpenCV, dan NumPy. PyTorch tidak diperlukan, jadi API-nya ringan.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from src import config, geometry
from src.detector import PADDING_COLOR, Detection, add_padding
from src.quality import LABELS
from src.quality_model import to_input

# Jarak fokus kamera dibanding sisi terpanjang foto. Dari 0,6 sampai 1,2, nilai ini paling sering memberi bentuk yang
# benar pada data train, dan cocok dengan kamera utama HP.
FOCAL_SHARE = 0.8

# Kalau keyakinan YOLO di bawah ini, fotonya juga dicoba dalam tiga posisi lain. Dipilih dari data val: 0,85 dan 0,90
# hampir sama hasilnya, dan hanya sekitar 2 dari 100 foto tegak yang ikut diputar.
SURE_FROM = 0.90


def open_session(path: Path, threads: int = 0) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads  # 0 berarti memakai semua inti CPU
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def to_square(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Kecilkan tanpa mengubah perbandingan sisi, lalu isi sisanya dengan abu-abu sampai menjadi persegi."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    w, h = round(width * scale), round(height * scale)
    left, top = (size - w) // 2, (size - h) // 2
    square = np.full((size, size, 3), PADDING_COLOR, np.uint8)
    square[top:top + h, left:left + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return square, scale, left, top


class OnnxDetector:
    """Pasangan ONNX dari DocumentDetector, dengan cara pakai yang sama."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        self.session = open_session(path, threads)
        self.input_name, self.image_size = self.session.get_inputs()[0].name, self.session.get_inputs()[0].shape[2]

    def find(self, image: np.ndarray, minimum_confidence: float = 0.05) -> Detection | None:
        framed, pad = add_padding(image)
        square, scale, left, top = to_square(framed, self.image_size)
        batch = square.transpose(2, 0, 1)[None].astype(np.float32) / 255
        guesses = self.session.run(None, {self.input_name: batch})[0][0]  # 17 baris: kotak (4), keyakinan (1), 4 titik x 3
        best = int(guesses[4].argmax())  # satu foto berisi satu dokumen, jadi cukup satu tebakan terbaik
        confidence = float(guesses[4, best])
        if confidence < minimum_confidence:
            return None
        corners = guesses[5:, best].reshape(4, 3)[:, :2]
        return Detection((corners - [left, top]) / scale - pad, confidence)


def turn_back(quad: np.ndarray, turns: int, width: int, height: int) -> np.ndarray:
    """Titik pada foto yang diputar dengan np.rot90(foto, turns), dikembalikan ke foto asli berukuran width x height."""
    for turn in range(turns, 0, -1):
        side = width if turn % 2 else height  # lebar foto sebelum putaran ini
        quad = np.column_stack([side - 1 - quad[:, 1], quad[:, 0]])
    return quad


def find_in_any_direction(image: np.ndarray, detector: OnnxDetector, minimum_confidence: float) -> Detection | None:
    """Cari dokumen, termasuk yang menyamping. Di data training hampir semua dokumen tegak, jadi yang menyamping terlewat.

    Kalau model belum yakin, foto diputar 90, 180, dan 270 derajat, lalu dipakai tebakan yang paling yakin.
    Dokumen yang terbalik sering langsung ditemukan pada posisi aslinya, jadi hasil lurusnya bisa tetap terbalik.
    """
    best = detector.find(image, minimum_confidence)
    if best is not None and best.confidence >= SURE_FROM:
        return best
    height, width = image.shape[:2]
    for turns in (1, 2, 3):
        found = detector.find(np.ascontiguousarray(np.rot90(image, turns)), minimum_confidence)
        if found is not None and (best is None or found.confidence > best.confidence):
            best = Detection(turn_back(found.quad, turns, width, height), found.confidence)
    return best


class OnnxQuality:
    def __init__(self, path: Path, threads: int = 0) -> None:
        self.session = open_session(path, threads)
        shape = self.session.get_inputs()[0].shape
        self.input_name, self.size = self.session.get_inputs()[0].name, (shape[3], shape[2])

    def score(self, document: np.ndarray) -> dict[str, float]:
        """Nilai 0 sampai 1 untuk setiap masalah."""
        logits = self.session.run(None, {self.input_name: to_input(document, self.size)[None]})[0][0]
        return {label: float(value) for label, value in zip(LABELS, 1 / (1 + np.exp(-logits)))}


@dataclass(frozen=True)
class DocumentReport:
    quad: np.ndarray            # empat sudut pada foto asli
    confidence: float
    document: np.ndarray        # dokumen yang sudah diluruskan
    lost_percent: float         # bagian dokumen yang berada di luar foto
    scores: dict[str, float]


def rectified_size(quad: np.ndarray, width: int, height: int) -> tuple[int, int]:
    """Kartu atau halaman paspor, dipilih dari perbandingan sisi dokumen yang sebenarnya.

    Dokumen yang difoto miring tampak lebih pendek, jadi kemiringannya dihitung dulu dari bentuk segi empatnya (cara
    Zhang dan He, 2004). Kalau hanya memakai panjang sisi di foto, bentuknya benar pada 8 dari 10 foto saja.
    """
    focal = FOCAL_SHARE * max(width, height)
    a, b, c, d = np.column_stack([(quad - [width / 2, height / 2]) / focal, np.ones(4)])  # dari kiri atas, searah jarum jam
    across = np.dot(np.cross(a, c), d) / np.dot(np.cross(b, c), d) * b - a
    down = np.dot(np.cross(a, c), b) / np.dot(np.cross(d, c), b) * d - a
    shape = np.linalg.norm(across) / np.linalg.norm(down)
    return min(set(config.RECTIFIED_SIZE.values()), key=lambda size: abs(np.log(size[0] / size[1] / shape)))


def check_document(image: np.ndarray, detector: OnnxDetector, quality: OnnxQuality, minimum_confidence: float,
                   any_direction: bool = True) -> DocumentReport | None:
    """Alur lengkap untuk satu foto RGB. None berarti tidak ada dokumen yang ditemukan."""
    small = geometry.shrink(image, config.WORKING_LONG_SIDE)
    found = find_in_any_direction(small, detector, minimum_confidence) if any_direction else detector.find(small, minimum_confidence)
    if found is None:
        return None
    height, width = image.shape[:2]
    quad = found.quad * (width / small.shape[1])
    document = geometry.rectify(image, quad, *rectified_size(quad, width, height))
    return DocumentReport(quad, found.confidence, document, geometry.lost_percent(quad, width, height), quality.score(document))
