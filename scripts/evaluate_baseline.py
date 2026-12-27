"""Pilih setelan baseline OpenCV pada foto training, lalu ukur pada semua foto dan frame video.

Jalankan dari folder proyek: python -m scripts.evaluate_baseline
"""
import argparse
from dataclasses import replace
from functools import partial
import time

import cv2
import numpy as np
import pandas as pd

from src import baseline, config
from src.evaluation import KEYS, compare, load_backgrounds, load_images, read_image, summarise, true_quad
from src.guard import Guard

WORKING_SIDES, AREA_POWERS = (200, 240, 280, 320, 400), (0.0, 0.125, 0.25, 0.375)
SPEED_SAMPLE = 100


def compare_settings(row: dict) -> list[dict]:
    """Nilai setiap pilihan setelan. Calon dokumen cukup dicari sekali per ukuran gambar."""
    cv2.setNumThreads(1)
    image, truth, results = read_image(row["file"]), true_quad(row), []
    for side in WORKING_SIDES:
        setting = baseline.EdgeSettings(working_side=side)
        candidates = baseline.find_candidates(image, setting)
        for power in AREA_POWERS:
            quad = baseline.choose(candidates, replace(setting, area_power=power))
            results.append({"working_side": side, "area_power": power, "iou": compare(quad, truth)["iou"]})
    return results


def measure(row: dict, setting: baseline.EdgeSettings) -> dict:
    cv2.setNumThreads(1)
    return compare(baseline.find_document(read_image(row["file"]), setting), true_quad(row))


def finds_something(file: str, setting: baseline.EdgeSettings) -> bool:
    cv2.setNumThreads(1)
    return baseline.find_document(read_image(file), setting) is not None


def median_milliseconds(files: list[str], setting: baseline.EdgeSettings) -> float:
    """Diukur satu per satu tanpa proses lain dari skrip ini, dengan satu thread."""
    cv2.setNumThreads(1)
    times = []
    for image in [read_image(file) for file in files]:
        start = time.perf_counter()
        baseline.find_document(image, setting)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    args = parser.parse_args()
    images, backgrounds, details, alarms = load_images(), load_backgrounds(), [], {}
    photos = images[images["source"] == "photo"]
    with Guard("evaluate_baseline") as guard:
        train = photos[photos["split"] == "train"].to_dict("records")
        tried = pd.DataFrame([r for rows in guard.map(compare_settings, train, args.workers) for r in rows])
        success = tried.assign(success=tried["iou"] >= 0.90).groupby(["working_side", "area_power"])["success"].mean()
        side, power = success.idxmax()
        versions = {"simple": baseline.SIMPLE, "improved": baseline.EdgeSettings(working_side=side, area_power=power)}
        for name, setting in versions.items():
            result = pd.DataFrame(guard.map(partial(measure, setting=setting), images.to_dict("records"), args.workers))
            details.append(pd.concat([images[KEYS], result], axis=1).assign(version=name))
            alarms[name] = pd.Series(list(guard.map(partial(finds_something, setting=setting), backgrounds["file"], args.workers))).groupby(backgrounds["split"]).mean()
    print("Berhasil (IoU minimal 0,90) pada foto training per setelan:\n", success.unstack().round(3).to_string(), sep="")
    print(f"Terpilih: sisi {side}, pangkat luas {power}\n")
    table = pd.concat(details, ignore_index=True)
    test_files = photos.loc[photos["split"] == "test", "file"].sample(SPEED_SAMPLE, random_state=config.SEED).tolist()
    speed = {name: median_milliseconds(test_files, setting) for name, setting in versions.items()}
    by_split = table.groupby(["version", "source", "split"]).apply(summarise, include_groups=False)
    by_split["median_ms"] = by_split.index.get_level_values("version").map(speed)
    by_condition = table[table["split"] == "test"].groupby(["version", "source", "condition"]).apply(summarise, include_groups=False)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(config.TABLES_DIR / "detection_baseline_per_image.csv", index=False)
    by_split.round(4).to_csv(config.TABLES_DIR / "detection_baseline.csv")
    by_condition.round(4).to_csv(config.TABLES_DIR / "detection_baseline_by_condition.csv")
    alarms = pd.DataFrame(alarms).T.rename_axis("version")
    alarms.round(4).to_csv(config.TABLES_DIR / "detection_baseline_false_alarms.csv")
    print(by_split.round(3).to_string(), "\n\nFoto test per kondisi:\n", by_condition.loc["improved", "photo"].round(3).to_string(),
          "\n\nLatar kosong yang dikira dokumen:\n", alarms.round(3).to_string(), sep="")


if __name__ == "__main__":
    main()
