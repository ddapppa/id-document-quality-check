"""Baseline kualitas foto: satu tanda dan satu batas untuk setiap masalah.

Batasnya dipilih pada data val, buatan dan asli, sama seperti model supaya perbandingannya adil.
Jalankan dari folder proyek: python -m scripts.evaluate_quality_baseline
Data uji baru diukur dengan menambahkan --final.
"""
import argparse

import cv2
import pandas as pd

from src import config
from src.evaluation import read_image
from src.guard import Guard
from src.quality import quality_signals
from src.quality_evaluation import choose_thresholds, load_labels, measure_labels

# Tanda yang dipakai dan arahnya: -1 berarti bermasalah kalau nilainya kecil.
RULES = {"blur": ("sharpness", -1), "glare": ("very_bright_percent", 1), "dark": ("brightness", -1), "overexposed": ("brightness", 1)}


def signals_of(file: str) -> dict:
    cv2.setNumThreads(1)
    return quality_signals(read_image(file))


def add_signals(table: pd.DataFrame, workers: int) -> pd.DataFrame:
    with Guard("evaluate_quality_baseline") as guard:
        signals = pd.DataFrame(guard.map(signals_of, table["file"], workers))
    return pd.concat([table.reset_index(drop=True), signals], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="ukur juga data test dan test_unseen")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    args = parser.parse_args()
    table = load_labels(["val", "test", "test_unseen"] if args.final else ["val"])
    table = add_signals(table, args.workers)
    for label, (signal, direction) in RULES.items():
        table[f"score_{label}"] = direction * table[signal]
    thresholds = choose_thresholds(table)
    result = measure_labels(table, thresholds)
    limits = {label: direction * thresholds[label] for label, (_, direction) in RULES.items()}
    for label, (signal, direction) in RULES.items():
        print(f"{label}: bermasalah kalau {signal} {'di bawah' if direction < 0 else 'di atas'} {limits[label]:.1f}")
    print("\n" + result.round(3).to_string())
    if args.final:
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        result.round(4).to_csv(config.TABLES_DIR / "quality_baseline.csv")
        table.round(6).to_csv(config.TABLES_DIR / "quality_baseline_per_image.csv", index=False)
        pd.Series(limits, name="limit").round(2).rename_axis("label").to_csv(config.TABLES_DIR / "quality_baseline_limits.csv")


if __name__ == "__main__":
    main()
