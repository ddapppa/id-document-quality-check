"""Ubah foto dan frame video menjadi data training YOLO pose: satu kotak dan empat titik sudut per gambar.

Potongan latar tanpa dokumen ikut dimasukkan dengan label kosong, sekitar 9% dari data training.

Jalankan dari folder proyek setelah prepare_images: python -m scripts.make_yolo_dataset
Kalau folder hasilnya sudah ada, tambahkan --overwrite untuk menghapus isinya dan membuatnya ulang.
"""
import argparse
import shutil

import cv2
import numpy as np
import pandas as pd

from src import config
from src.detector import add_padding
from src.evaluation import load_backgrounds, load_images
from src.guard import Guard, write_safely

OUTPUT_DIR = config.PROCESSED_DIR / "yolo"
LONG_SIDE = 960
TRAIN_BACKGROUNDS = 240


def label_line(quad: np.ndarray, width: int, height: int, pad: int) -> str:
    """Satu baris label YOLO. Koordinat 0-1 terhadap gambar yang sudah diberi bingkai.

    Tanda titik: 2 terlihat, 1 di luar foto tetapi masih di dalam bingkai, 0 di luar bingkai (diabaikan saat training).
    """
    size = np.array([width + 2 * pad, height + 2 * pad], float)
    points = (quad + pad) / size
    in_frame = ((points >= 0) & (points <= 1)).all(axis=1)
    in_photo = ((quad >= 0) & (quad <= [width, height])).all(axis=1)
    points = points.clip(0, 1)
    low, high = points.min(axis=0), points.max(axis=0)
    values = [*(low + high) / 2, *(high - low)]
    for point, inside_frame, inside_photo in zip(points, in_frame, in_photo):
        values += [*point, 2 if inside_photo else int(inside_frame)]
    return "0 " + " ".join(f"{value:.6g}" for value in values)


def convert(row: dict) -> tuple[str, str]:
    cv2.setNumThreads(1)
    image = cv2.imdecode(np.frombuffer((config.PROCESSED_DIR / row["file"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    framed, pad = add_padding(image)
    scale = LONG_SIDE / max(framed.shape[:2])
    framed = cv2.resize(framed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    name = row["file"].replace("/", "_").removesuffix(".jpg")
    encoded = cv2.imencode(".jpg", framed, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
    write_safely(OUTPUT_DIR / "images" / row["split"] / f"{name}.jpg", encoded.tobytes())
    label = ""  # kosong berarti tidak ada dokumen
    if row["source"] != "background":
        label = label_line(np.array([[row[f"x{i}"], row[f"y{i}"]] for i in range(4)]), width, height, pad) + "\n"
    write_safely(OUTPUT_DIR / "labels" / row["split"] / f"{name}.txt", label.encode("utf-8"))
    return row["split"], row["file"].split("/")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    parser.add_argument("--overwrite", action="store_true", help="hapus hasil lama lebih dulu")
    args = parser.parse_args()
    if OUTPUT_DIR.exists() and not args.overwrite:
        raise SystemExit(f"{OUTPUT_DIR} sudah ada. Tambahkan --overwrite untuk menghapus isinya dan membuatnya ulang.")
    table = load_images()
    leaked = table.groupby(["document_type", "number"])["split"].nunique()
    if (leaked > 1).any():
        raise ValueError("Ada dokumen yang muncul di lebih dari satu bagian data")
    backgrounds = load_backgrounds()
    in_train = backgrounds["split"] == "train"
    backgrounds = pd.concat([backgrounds[in_train].sample(TRAIN_BACKGROUNDS, random_state=config.SEED), backgrounds[~in_train]])
    table = pd.concat([table, backgrounds], ignore_index=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)  # seluruh isinya buatan skrip ini
    for split in table["split"].unique():
        for kind in ("images", "labels"):
            (OUTPUT_DIR / kind / split).mkdir(parents=True)
    with Guard("make_yolo_dataset") as guard:
        done = pd.DataFrame(guard.map(convert, table.to_dict("records"), args.workers), columns=["split", "source"])
    write_safely(OUTPUT_DIR / "data.yaml", "\n".join([
        f"path: {OUTPUT_DIR.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names: {0: document}",
        "kpt_shape: [4, 3]", "flip_idx: [1, 0, 3, 2]", ""]).encode("utf-8"))
    print(pd.crosstab(done["split"], done["source"], margins=True).to_string())


if __name__ == "__main__":
    main()
