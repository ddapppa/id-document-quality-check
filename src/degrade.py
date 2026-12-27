"""Membuat masalah foto secara buatan pada dokumen yang sudah diluruskan: silau, buram, gelap, terlalu terang.

Urutannya mengikuti kamera sungguhan: pantulan ada di dokumen, lalu lensa mengaburkan, lalu cahaya masuk
terlalu sedikit atau terlalu banyak, dan terakhir sensor menambah bintik.
"""
import cv2
import numpy as np


def smooth_noise(rng: np.random.Generator, height: int, width: int, columns: int, rows: int) -> np.ndarray:
    """Pola acak yang halus. Semakin banyak kolom dan baris, semakin rapat polanya."""
    return cv2.resize(rng.standard_normal((rows, columns)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)


def glare_mask(rng: np.random.Generator, height: int, width: int, half_width: float, strength: float) -> np.ndarray:
    """Topeng pantulan 0 sampai 1, meniru laminasi yang tidak rata.

    Bentuknya pita cahaya bergelombang yang berserat searah pitanya, jadi sebagian tulisan masih tembus.
    half_width adalah setengah lebar pita dibagi lebar dokumen, strength seberapa pekat putihnya.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float32) / width
    angle, wave = rng.uniform(0, np.pi), 0.05 * smooth_noise(rng, height, width, 4, 3) + 0.01 * smooth_noise(rng, height, width, 14, 9)
    x, y = x - np.float32(rng.uniform(0.1, 0.9)), y - np.float32(rng.uniform(0.05, 0.6))
    across, along = x * np.cos(angle) + y * np.sin(angle) + wave, y * np.cos(angle) - x * np.sin(angle)
    grid = rng.standard_normal((64, 64)).astype(np.float32)
    fibres = cv2.remap(grid, np.float32(across * rng.uniform(8, 22) + 32), np.float32(along * rng.uniform(2, 6) + 32), cv2.INTER_CUBIC)
    light = np.exp(-np.square(across / half_width)) * (1 + 0.5 * fibres)
    white = np.clip((light - rng.uniform(0.1, 0.4)) / rng.uniform(0.35, 1.0), 0, 1) * strength
    return cv2.GaussianBlur(white.astype(np.float32), (0, 0), 1.0)


def add_glare(image: np.ndarray, mask: np.ndarray, warmth: float = 0.0) -> np.ndarray:
    light = np.float32([255, 253 - 4 * warmth, 248 - 18 * warmth])
    return np.clip(image + (light - image) * mask[..., None], 0, 255).astype(np.uint8)


def defocus(image: np.ndarray, sigma: float) -> np.ndarray:
    """Buram karena fokus meleset. sigma dalam piksel pada dokumen selebar 800 piksel."""
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0 else image


def shake(image: np.ndarray, length: float, angle: float) -> np.ndarray:
    """Buram karena tangan bergerak sejauh length piksel ke arah angle (radian)."""
    size = int(np.ceil(length)) | 1
    kernel, middle = np.zeros((size, size), np.float32), (size - 1) / 2
    reach = np.array([np.cos(angle), np.sin(angle)]) * (length - 1) / 2
    start, end = [tuple(int(round(v * 16)) for v in middle + sign * reach) for sign in (-1, 1)]
    cv2.line(kernel, start, end, 1.0, 1, cv2.LINE_AA, shift=4)
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)


def expose(image: np.ndarray, factor: float, headroom: float = 0.0) -> np.ndarray:
    """Kalikan jumlah cahaya. Di bawah 1 menjadi gelap, di atas 1 menjadi terlalu terang.

    headroom untuk foto yang punya pantulan asli: piksel yang sudah putih penuh dianggap aslinya (1 + headroom) kali
    lebih terang, jadi pantulannya tetap putih saat fotonya digelapkan dan tidak berubah menjadi abu-abu.
    """
    curve = np.power(np.arange(256) / 255, 2.2) * factor
    if not headroom:
        return cv2.LUT(image, np.round(np.clip(curve, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    # Putihnya dinilai dari ketiga warna sekaligus. Kalau dihitung per warna, tepi pantulannya menjadi warna-warni.
    white = np.clip((image.min(axis=2, keepdims=True) - 235.0) / 20, 0, 1)
    return np.round(np.clip(curve[image] * (1 + headroom * white), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def add_noise(image: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    """Bintik sensor, sedikit dihaluskan karena HP selalu mengurangi bintik."""
    noise = cv2.GaussianBlur(rng.normal(0, 1, image.shape).astype(np.float32), (0, 0), 0.7)
    return np.clip(image + noise / noise.std() * amount, 0, 255).astype(np.uint8)
