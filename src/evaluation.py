"""Penilaian letak dokumen. Dipakai bersama oleh baseline dan YOLO supaya perbandingannya adil."""
import cv2
import numpy as np
import pandas as pd

from src import config, geometry

KEYS = ["source", "document_type", "number", "frame", "condition", "phone", "split"]


def load_images() -> pd.DataFrame:
    """Daftar semua foto dan frame video yang sudah disiapkan."""
    return pd.concat([pd.read_csv(config.PROCESSED_DIR / f"{folder}.csv").assign(source=source)
                      for source, folder in (("photo", "photos"), ("clip", "clips"))], ignore_index=True)


def load_backgrounds() -> pd.DataFrame:
    """Potongan latar tanpa dokumen, satu dari setiap foto, untuk mengukur alarm palsu."""
    photos = pd.read_csv(config.PROCESSED_DIR / "photos.csv")
    return photos[["document_type", "number", "condition", "phone", "split", "background_file"]].rename(columns={"background_file": "file"}).assign(source="background")


def read_image(file: str) -> np.ndarray:
    """Baca gambar dari data/processed sebagai RGB."""
    data = np.frombuffer((config.PROCESSED_DIR / file).read_bytes(), np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def true_quad(row: dict) -> np.ndarray:
    return np.float32([[row[f"x{i}"], row[f"y{i}"]] for i in range(4)])


def compare(quad: np.ndarray | None, truth: np.ndarray) -> dict:
    """Nilai satu tebakan. Dokumen yang tidak ditemukan mendapat IoU 0."""
    if quad is None:
        return {"found": False, "iou": 0.0, "corner_error": np.nan}
    return {"found": True, "iou": geometry.quad_iou(quad, truth), "corner_error": geometry.corner_error(quad, truth)}


def box_iou(quad: np.ndarray, truth: np.ndarray) -> float:
    """IoU dua kotak tegak yang membungkus kedua segi empat."""
    boxes = []
    for corners in (quad, truth):
        (x0, y0), (x1, y1) = np.min(corners, axis=0), np.max(corners, axis=0)
        boxes.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return geometry.quad_iou(*boxes)


def box_map(table: pd.DataFrame) -> float:
    """mAP50-95 kotak, dihitung seperti COCO. Setiap gambar berisi satu dokumen dan satu tebakan terbaik.

    Latar kosong tidak ikut di sini karena dinilai terpisah sebagai alarm palsu.
    """
    ranked = table[table["found"]].sort_values("confidence", ascending=False, kind="stable")["box_iou"].to_numpy()
    scores = []
    for limit in np.linspace(0.50, 0.95, 10):
        hits = np.cumsum(ranked >= limit)
        precision = np.maximum.accumulate((hits / np.arange(1, len(hits) + 1))[::-1])[::-1]
        scores.append(np.append(precision, 0)[np.searchsorted(hits / len(table), np.linspace(0, 1, 101))].mean())
    return float(np.mean(scores))


def summarise(table: pd.DataFrame) -> pd.Series:
    return pd.Series({"images": len(table), "found": table["found"].mean(), "mean_iou": table["iou"].mean(),
                      "iou_at_least_0.75": (table["iou"] >= 0.75).mean(), "iou_at_least_0.90": (table["iou"] >= 0.90).mean(),
                      "median_corner_error": table["corner_error"].median()})
