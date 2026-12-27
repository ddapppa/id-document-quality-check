"""Baseline tanpa machine learning: cari dokumen dari tepi dan kontur dengan OpenCV."""
from dataclasses import dataclass

import cv2
import numpy as np

from src import geometry


@dataclass(frozen=True)
class EdgeSettings:
    working_side: int = 240                                            # sisi terpanjang gambar saat diproses
    channels: tuple[str, ...] = ("gray", "saturation", "lab_a", "lab_b")  # sudut pandang warna yang dicari tepinya
    blurs: tuple[int, ...] = (3, 7, 11)                                # ukuran penghalus sebelum mencari tepi
    thresholds: tuple[tuple[int, int], ...] = ((10, 30), (20, 60), (50, 150))  # ambang bawah dan atas Canny
    rule: str = "edge_support"                                         # cara memilih satu calon: edge_support atau largest
    area_power: float = 0.125                                          # makin besar, makin memihak calon yang luas


SIMPLE = EdgeSettings(working_side=640, channels=("gray",), blurs=(9,), thresholds=((20, 60),), rule="largest")


@dataclass(frozen=True)
class Candidate:
    quad: np.ndarray      # empat sudut dalam koordinat gambar asli
    area: float           # luas terhadap luas gambar
    edge_support: float   # bagian garis tepinya yang benar-benar menempel pada tepi di gambar
    aspect: float         # sisi panjang dibagi sisi pendek


def _color_planes(image: np.ndarray) -> dict[str, np.ndarray]:
    lab, hsv = cv2.cvtColor(image, cv2.COLOR_RGB2LAB), cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return {"gray": cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), "saturation": hsv[..., 1], "lab_a": lab[..., 1], "lab_b": lab[..., 2]}


def _edge_support(quad: np.ndarray, distance: np.ndarray) -> float:
    """Rata-rata keempat sisi, ditambah bobot kecil untuk sisi yang paling lemah."""
    sides = [np.linspace(quad[i], quad[(i + 1) % 4], 60)[3:-3] for i in range(4)]
    points = np.concatenate(sides).round().astype(int)
    height, width = distance.shape
    inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    near = np.zeros(len(points))
    near[inside] = distance[points[inside, 1], points[inside, 0]] <= 2
    per_side = near.reshape(4, -1).mean(axis=1)
    return float(per_side.mean() + 0.3 * per_side.min())


def find_candidates(image: np.ndarray, settings: EdgeSettings = EdgeSettings()) -> list[Candidate]:
    """Semua segi empat yang mungkin dokumen."""
    scale = settings.working_side / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    planes = _color_planes(small)
    total = small.shape[0] * small.shape[1]
    reference = cv2.Canny(cv2.GaussianBlur(planes["gray"], (5, 5), 0), 30, 90)
    distance = cv2.distanceTransform(255 - reference, cv2.DIST_L2, 3)
    found = []
    for channel in settings.channels:
        for blur in settings.blurs:
            smooth = cv2.GaussianBlur(planes[channel], (blur, blur), 0)
            for low, high in settings.thresholds:
                edges = cv2.dilate(cv2.Canny(smooth, low, high), np.ones((2, 2), np.uint8))
                for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    hull = cv2.convexHull(contour)
                    area = cv2.contourArea(hull)
                    if not 0.03 * total < area < 0.9 * total:
                        continue
                    for tolerance in (0.02, 0.04, 0.06):
                        corners = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
                        if len(corners) == 4 and cv2.contourArea(corners) > 0.85 * area:
                            quad = geometry.order_corners(corners.reshape(4, 2))
                            top, right, bottom, left = (np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4))
                            long, short = max(top + bottom, left + right), min(top + bottom, left + right)
                            found.append(Candidate(quad / scale, cv2.contourArea(corners) / total, _edge_support(quad, distance), long / short))
                            break
    return found


def choose(candidates: list[Candidate], settings: EdgeSettings = EdgeSettings()) -> np.ndarray | None:
    """Pilih satu calon, atau None kalau tidak ada yang masuk akal."""
    if settings.rule == "largest":
        scores = [c.area for c in candidates]
    else:
        # Kartu dan halaman paspor punya perbandingan sisi 1,42-1,59; dilonggarkan karena foto bisa miring.
        scores = [c.edge_support * c.area ** settings.area_power * (1.2 <= c.aspect <= 2.0) for c in candidates]
    return candidates[int(np.argmax(scores))].quad if scores and max(scores) > 0 else None


def find_document(image: np.ndarray, settings: EdgeSettings = EdgeSettings()) -> np.ndarray | None:
    """Empat sudut dokumen dalam koordinat gambar asli, atau None kalau tidak ketemu."""
    return choose(find_candidates(image, settings), settings)
