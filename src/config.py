"""Lokasi folder dan aturan tetap proyek. Semua angka di sini ditentukan sebelum ada model yang dilatih."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "midv-2020"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

SEED = 42

ID_CARD_TYPES = ("alb_id", "esp_id", "est_id", "fin_id", "svk_id")
PASSPORT_TYPES = ("aze_passport", "grc_passport", "lva_passport", "rus_internalpassport", "srb_passport")
DOCUMENT_TYPES = ID_CARD_TYPES + PASSPORT_TYPES

# Kondisi pemotretan per nomor dokumen, disalin dari readme.txt resmi MIDV-2020.
# Format: (nomor awal, nomor akhir, kondisi, HP)
PHOTO_CONDITIONS = (
    (0, 9, "projective", "iphone_xr"), (10, 19, "projective", "samsung_s10"),
    (20, 24, "text_background", "iphone_xr"), (25, 29, "text_background", "samsung_s10"),
    (30, 34, "keyboard_background", "iphone_xr"), (35, 39, "keyboard_background", "samsung_s10"),
    (40, 44, "outdoor", "iphone_xr"), (45, 49, "outdoor", "samsung_s10"),
    (50, 54, "table_background", "iphone_xr"), (55, 59, "table_background", "samsung_s10"),
    (60, 64, "highlight", "iphone_xr"), (65, 69, "highlight", "samsung_s10"),
    (70, 79, "low_light", "iphone_xr"), (80, 89, "low_light", "samsung_s10"),
    (90, 94, "cloth_background", "iphone_xr"), (95, 99, "cloth_background", "samsung_s10"),
)
CLIP_CONDITIONS = (
    (0, 9, "low_light", "samsung_s10"), (10, 19, "low_light", "iphone_xr"),
    (20, 24, "keyboard_background", "samsung_s10"), (25, 29, "keyboard_background", "iphone_xr"),
    (30, 34, "table_background", "samsung_s10"), (35, 39, "table_background", "iphone_xr"),
    (40, 44, "cloth_background", "samsung_s10"), (45, 49, "cloth_background", "iphone_xr"),
    (50, 54, "text_background", "samsung_s10"), (55, 59, "text_background", "iphone_xr"),
    (60, 64, "outdoor", "samsung_s10"), (65, 69, "outdoor", "iphone_xr"),
    (70, 79, "projective", "samsung_s10"), (80, 89, "projective", "iphone_xr"),
    (90, 94, "highlight", "samsung_s10"), (95, 99, "highlight", "iphone_xr"),
)

# Ukuran dokumen setelah diluruskan (lebar, tinggi) dalam piksel, mengikuti ukuran fisik standar:
# kartu ID-1 85,60 x 53,98 mm dan halaman paspor 125 x 88 mm.
RECTIFIED_SIZE = {**{t: (800, 504) for t in ID_CARD_TYPES}, **{t: (800, 563) for t in PASSPORT_TYPES}}

# Dokumen dianggap terpotong kalau lebih dari 2% luasnya berada di luar gambar. Kebanyakan frame video yang
# sudutnya keluar gambar hanya kehilangan ujung sudut (median 0,8%) dan masih terbaca utuh.
CUT_OFF_FROM_PERCENT = 2.0

# Foto dikecilkan sampai sisi terpanjangnya sebesar ini sebelum dokumen dicari.
WORKING_LONG_SIDE = 1280

# Bingkai kosong di sekeliling foto untuk YOLO, terhadap sisi terpanjang. Dengan 10%, 98% frame yang
# terpotong masih punya keempat sudutnya di dalam bingkai.
PADDING_SHARE = 0.10

# Batas aman untuk komputer dengan RAM 16 GB dan RTX 3060 12 GB. Dijaga oleh src/guard.py.
LOGS_DIR = ROOT / "runs" / "logs"
LOG_EVERY_SECONDS = 2
MAX_RAM_PERCENT = 90
MAX_GPU_TEMPERATURE = 85  # derajat Celsius
MAX_WORKERS = 2  # di Windows, setiap proses pembaca data training memuat PyTorch sendiri (0,4-0,5 GB RAM)
