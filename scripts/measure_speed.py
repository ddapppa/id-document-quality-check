"""Ukur ukuran file dan kecepatan versi FP32 dan INT8 di CPU, satu gambar setiap kali.

Jalankan dari folder proyek saat komputer tidak sedang bekerja berat: python -m scripts.measure_speed
Fotonya dari data val. Yang dihitung hanya waktu modelnya, tanpa membuka dan mengecilkan foto.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src import config
from src.detector import add_padding
from src.evaluation import load_images, read_image
from src.guard import Guard
from src.inference import open_session, to_square
from src.quality_model import to_input

ONNX_DIR = config.MODELS_DIR / "onnx"
VERSIONS = ("fp32", "int8")
IMAGES = 50
ROUNDS = 3
WARM_UP = 10


def load_inputs() -> dict[str, list[np.ndarray]]:
    """Masukan yang sudah siap untuk setiap model, dari foto yang sama."""
    images = load_images()
    photos = images[(images["source"] == "photo") & (images["split"] == "val")].sample(IMAGES, random_state=config.SEED)
    squares = (to_square(add_padding(read_image(file))[0], 640)[0] for file in photos["file"])
    return {"detector": [square.transpose(2, 0, 1)[None].astype(np.float32) / 255 for square in squares],
            "quality": [to_input(read_image(file))[None] for file in photos["rectified_file"]]}


def run_once(file: Path, inputs: list[np.ndarray], threads: int, guard: Guard) -> list[float]:
    """Waktu setiap gambar dalam milidetik.

    Hanya satu versi yang terbuka setiap kali. Kalau dua, thread milik versi yang menganggur ikut memakai inti CPU.
    """
    session = open_session(file, threads)
    name, times = session.get_inputs()[0].name, []
    for batch in inputs[:WARM_UP]:
        session.run(None, {name: batch})
    for batch in inputs:
        guard.check()
        start = time.perf_counter()
        session.run(None, {name: batch})
        times.append((time.perf_counter() - start) * 1000)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2], help="jumlah inti CPU yang dicoba satu per satu; Ryzen 5 5600 punya 6")
    args = parser.parse_args()
    rows = []
    with Guard("measure_speed", cores=max(args.threads)) as guard:
        for model, inputs in load_inputs().items():
            files = {version: ONNX_DIR / f"{model}_{version}.onnx" for version in VERSIONS}
            for threads in args.threads:
                times = {version: [] for version in VERSIONS}
                for _ in range(ROUNDS):  # bergantian, supaya gangguan sesaat mengenai kedua versi
                    for version, file in files.items():
                        times[version] += run_once(file, inputs, threads, guard)
                rows += [{"model": model, "version": version, "threads": threads, "size_mb": files[version].stat().st_size / 1e6,
                          "median_ms": np.median(values), "p95_ms": np.percentile(values, 95)} for version, values in times.items()]
    table = pd.DataFrame(rows).round(2)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / "speed.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
