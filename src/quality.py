"""Tanda kualitas foto yang bisa dihitung tanpa machine learning, diukur pada dokumen yang sudah diluruskan."""
import cv2
import numpy as np

# Masalah yang dinilai model. Terpotong tidak termasuk, karena dihitung dari letak sudutnya.
LABELS = ["blur", "glare", "dark", "overexposed"]

# Batas "sangat terang" pada skala 0-255. Dari 215 sampai 250, nilai 225 paling membedakan foto berpantulan
# cahaya dari foto lain pada data train (AUC 0,92; batas 250 hanya 0,82).
VERY_BRIGHT_FROM = 225

# Jumlah cahaya dibanding dokumen sejenis pada kondisi normal. Di antara dua batas ini dianggap ragu-ragu.
DARK_UP_TO, LIT_FROM = 0.45, 0.65


def quality_signals(document: np.ndarray) -> dict[str, float]:
    """Kecerahan rata-rata, persentase piksel sangat terang, dan ketajaman (variansi Laplacian)."""
    gray = cv2.cvtColor(document, cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(gray.mean()),
        "very_bright_percent": float((gray >= VERY_BRIGHT_FROM).mean() * 100),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def light_amount(document: np.ndarray) -> float:
    """Rata-rata cahaya yang diterima, setelah kurva gamma foto dibalik. Setengah cahaya menghasilkan setengah nilai."""
    gray = cv2.cvtColor(document, cv2.COLOR_RGB2GRAY)
    return float(np.power(gray / 255.0, 2.2).mean())
