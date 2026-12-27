"""Buat salinan gambar yang tegak dan lebih kecil, potongan dokumen yang sudah diluruskan, dan daftar labelnya.

Jalankan dari folder proyek:
    python -m scripts.prepare_images photo
    python -m scripts.prepare_images clip

Untuk video, diambil 4 frame berjarak sama dari setiap klip, karena frame yang berdekatan hampir kembar.
Dari setiap foto diambil juga satu potongan latar tanpa dokumen, supaya model mengenal foto yang tidak berisi dokumen.
Data asli tidak diubah. Hasilnya di data/processed: photos.csv dan clips.csv beserta gambarnya.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import config, dataset, geometry
from src.guard import Guard, write_safely

FRAMES_PER_CLIP = 4
SOURCES = {"photo": ("photos", dataset.photo_index), "clip": ("clips", dataset.clip_index)}


def save_jpeg(image: np.ndarray, relative: Path) -> str:
    target = config.PROCESSED_DIR / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    write_safely(target, encoded.tobytes())
    return relative.as_posix()


def prepare(row: dict) -> dict:
    cv2.setNumThreads(1)
    image = dataset.load_image(row["path"])
    height, width = image.shape[:2]
    small = geometry.shrink(image, config.WORKING_LONG_SIDE)
    name = f"{row['number']:02d}" + (f"_{row['frame']:06d}" if "frame" in row else "") + ".jpg"
    # Potongan diambil dari gambar asli, bukan dari salinan kecil, supaya ketajamannya tidak ikut turun.
    flat = geometry.rectify(image, row["quad"], *config.RECTIFIED_SIZE[row["document_type"]])
    lost = geometry.lost_percent(row["quad"], width, height)
    quad = row["quad"] * [small.shape[1] / width, small.shape[0] / height]
    record = {k: row[k] for k in ("document_type", "number", "frame", "condition", "phone", "split") if k in row}
    record |= {"file": save_jpeg(small, Path(row["folder"]) / row["document_type"] / name),
               "rectified_file": save_jpeg(flat, Path(row["folder"] + "_rectified") / row["document_type"] / name),
               "width": small.shape[1], "height": small.shape[0], "original_width": width, "original_height": height,
               "lost_percent": round(lost, 2), "cut_off": lost > config.CUT_OFF_FROM_PERCENT}
    if row["folder"] == "photos":
        rng = np.random.default_rng([config.SEED, config.DOCUMENT_TYPES.index(row["document_type"]), row["number"]])
        x0, y0, x1, y1 = geometry.background_box(rng, row["quad"], width, height)
        background = geometry.shrink(image[y0:y1, x0:x1], config.WORKING_LONG_SIDE)
        record["background_file"] = save_jpeg(background, Path("backgrounds") / row["document_type"] / name)
    return record | {f"{axis}{i}": round(float(quad[i, j]), 2) for i in range(4) for j, axis in enumerate("xy")}


def spread_frames(index: pd.DataFrame, count: int = FRAMES_PER_CLIP) -> pd.DataFrame:
    """Ambil frame berjarak sama dari awal sampai akhir setiap klip."""
    groups = index.groupby(["document_type", "number"])
    position, size = groups.cumcount(), groups["frame"].transform("size")
    picks = np.linspace(0, 1, count + 2)[1:-1]
    chosen = np.zeros(len(index), bool)
    for share in picks:
        chosen |= (position == (share * (size - 1)).round()).to_numpy()
    return index[chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    args = parser.parse_args()
    folder, read_index = SOURCES[args.source]
    index = read_index()
    if args.source == "clip":
        index = spread_frames(index)
    rows = index.assign(folder=folder).to_dict("records")
    with Guard(f"prepare_images_{args.source}") as guard:
        table = pd.DataFrame(guard.map(prepare, rows, args.workers))
    write_safely(config.PROCESSED_DIR / f"{folder}.csv", table.to_csv(index=False).encode("utf-8"))
    print(f"{len(table)} gambar siap, {table['cut_off'].sum()} di antaranya terpotong lebih dari {config.CUT_OFF_FROM_PERCENT:.0f}%")
    print(table.groupby("split").agg(gambar=("cut_off", "size"), terpotong=("cut_off", "sum")).to_string())


if __name__ == "__main__":
    main()
