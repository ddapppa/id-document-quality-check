"""Hitungan bentuk segi empat: tumpang tindih, jarak sudut, dan pelurusan dokumen."""
import cv2
import numpy as np


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Luas irisan dibagi luas gabungan dua segi empat cembung. 1 berarti persis sama."""
    a, b = cv2.convexHull(np.float32(a)), cv2.convexHull(np.float32(b))
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return float(intersection / union) if union > 0 else 0.0


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Urutkan sudut searah jarum jam mulai dari yang paling dekat ke kiri atas gambar."""
    quad = np.float32(quad)
    center = quad.mean(axis=0)
    clockwise = quad[np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))]
    return np.roll(clockwise, -int(np.argmin(clockwise.sum(axis=1))), axis=0)


def corner_error(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Rata-rata jarak keempat sudut dibagi panjang diagonal dokumen. Arah atas-bawah dokumen diabaikan."""
    predicted, truth = order_corners(predicted), order_corners(truth)
    diagonal = max(np.linalg.norm(truth[0] - truth[2]), np.linalg.norm(truth[1] - truth[3]))
    return float(min(np.linalg.norm(np.roll(predicted, k, axis=0) - truth, axis=1).mean() for k in range(4)) / diagonal)


def shrink(image: np.ndarray, long_side: int) -> np.ndarray:
    """Kecilkan gambar sampai sisi terpanjangnya sebesar long_side. Gambar yang sudah kecil tidak diubah."""
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def background_box(rng: np.random.Generator, quad: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Kotak berbentuk foto 3:4 di latar yang paling luas, tanpa menyentuh dokumen: kiri, atas, kanan, bawah."""
    gap = 0.03 * max(width, height)
    (left, top), (right, bottom) = np.min(quad, axis=0) - gap, np.max(quad, axis=0) + gap
    choices = []
    for x0, y0, x1, y1 in ((0, 0, left, height), (right, 0, width, height), (0, 0, width, top), (0, bottom, width, height)):
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        for shape in (3 / 4, 4 / 3):
            w = max(0.0, min(x1 - x0, (y1 - y0) * shape))
            choices.append((w * w / shape, x0, y0, x1, y1, w, w / shape))
    _, x0, y0, x1, y1, w, h = max(choices)
    x, y = x0 + rng.random() * max(0.0, x1 - x0 - w), y0 + rng.random() * max(0.0, y1 - y0 - h)
    return int(x), int(y), int(x + w), int(y + h)


def rectify(image: np.ndarray, quad: np.ndarray, width: int, height: int) -> np.ndarray:
    """Luruskan dokumen menjadi persegi panjang tegak dengan perspective transform.

    Dokumen yang lebih besar dari ukuran tujuan diluruskan pada 2 sampai 4 kali ukuran tujuan, lalu dikecilkan
    dengan merata-ratakan piksel. Tanpa itu tepi huruf bergerigi, dan foto dari dekat tampak lebih tajam
    daripada foto dari jauh padahal fokusnya sama.
    """
    quad = np.float32(quad)
    top, right, bottom, left = (float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4))
    factor = int(np.clip(np.ceil(max(top / width, bottom / width, left / height, right / height)), 1, 4))
    w, h = width * factor, height * factor
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    flat = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (w, h))
    return cv2.resize(flat, (width, height), interpolation=cv2.INTER_AREA) if factor > 1 else flat


def lost_percent(quad: np.ndarray, width: int, height: int) -> float:
    """Persentase luas dokumen yang berada di luar gambar."""
    quad = cv2.convexHull(np.float32(quad))
    frame = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    inside, _ = cv2.intersectConvexConvex(quad, frame)
    return float(max(0.0, 1 - inside / cv2.contourArea(quad)) * 100)
