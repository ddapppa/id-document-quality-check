"""Ukur ketajaman 12 frame dari setiap klip val dan uji, untuk mencari contoh buram asli yang lalu dilihat satu per satu.

Jalankan dari folder proyek: python -m scripts.find_blurry_frames
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from scripts.prepare_images import spread_frames
from src import config, dataset, geometry
from src.guard import Guard, write_safely
from src.quality import light_amount, quality_signals


def measure(row: dict) -> dict:
    cv2.setNumThreads(1)
    data = np.fromfile(row["path"], np.uint8)
    half = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_2), cv2.COLOR_BGR2RGB)  # setengah ukuran, lebih cepat
    document = geometry.rectify(half, row["quad"] / 2, *config.RECTIFIED_SIZE[row["document_type"]])
    # Dibagi jumlah cahaya, karena foto redup selalu tampak kurang tajam pada ukuran ini.
    return {key: row[key] for key in ("document_type", "number", "frame", "condition", "phone", "split")} | {
        "sharpness": quality_signals(document)["sharpness"] / light_amount(document)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    args = parser.parse_args()
    index = dataset.clip_index()
    rows = spread_frames(index[index["split"] != "train"], 12).to_dict("records")
    with Guard("find_blurry_frames") as guard:
        table = pd.DataFrame(guard.map(measure, rows, args.workers))
    table["share_of_clip_best"] = table["sharpness"] / table.groupby(["document_type", "number"])["sharpness"].transform("max")
    table["share_of_type_median"] = table["sharpness"] / table.groupby("document_type")["sharpness"].transform("median")
    write_safely(config.PROCESSED_DIR / "frame_sharpness.csv", table.round(4).to_csv(index=False).encode("utf-8"))
    print(f"{len(table)} frame diukur dari {len(table.groupby(['document_type', 'number']))} klip")


if __name__ == "__main__":
    main()
