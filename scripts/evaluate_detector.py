"""Ukur YOLO dengan penilaian yang sama seperti baseline.

Jalankan dari folder proyek:
    python -m scripts.evaluate_detector --weights models/detector/yolo26n_pose/weights/best.pt
Bobotnya boleh berakhiran .pt (PyTorch) atau .onnx. Bawaannya hanya data val, untuk memilih model. Data uji dibuka sekali di akhir dengan menambahkan --final.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, geometry
from src.detector import DocumentDetector
from src.evaluation import KEYS, box_iou, box_map, compare, load_backgrounds, load_images, read_image, summarise, true_quad
from src.guard import Guard
from src.inference import OnnxDetector


def compare_with_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Berapa gambar yang hanya berhasil di salah satu cara, dihitung pada gambar yang sama."""
    baseline = pd.read_csv(config.TABLES_DIR / "detection_baseline_per_image.csv")
    baseline = baseline[baseline["version"] == "improved"]
    both = table.merge(baseline[KEYS + ["iou"]], on=KEYS, suffixes=("", "_baseline"), validate="one_to_one")
    if len(both) != len(table):
        raise ValueError(f"Hanya {len(both)} dari {len(table)} gambar yang ada di hasil baseline")
    yolo, base = both["iou"] >= 0.90, both["iou_baseline"] >= 0.90
    counts = pd.DataFrame({"yolo": yolo, "baseline": base, "only_yolo": yolo & ~base, "only_baseline": base & ~yolo})
    return counts.groupby([both["source"], both["split"]]).sum()


def false_alarms(documents: pd.DataFrame, backgrounds: pd.DataFrame) -> pd.DataFrame:
    """Untuk beberapa batas keyakinan: berapa dokumen yang ditemukan dan berapa latar kosong yang dikira dokumen."""
    rows = {}
    for limit in (0.05, 0.10, 0.25, 0.50, 0.75):
        found = (documents["confidence"] >= limit).groupby([documents["split"], documents["source"]]).mean().unstack()
        rows[limit] = found.assign(background=(backgrounds["confidence"] >= limit).groupby(backgrounds["split"]).mean())
    return pd.concat(rows, names=["minimum_confidence"])


def cut_off_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Dokumen terpotong menurut sudut tebakan, dengan batas yang sama seperti labelnya. Yang tidak ditemukan dihitung terlewat."""
    truth, guess = table["cut_off"].astype(bool), table["lost_guess"] > config.CUT_OFF_FROM_PERCENT
    counts = pd.DataFrame({"images": True, "cut_off": truth, "found": truth & guess, "missed": truth & ~guess, "false_alarms": guess & ~truth})
    return counts.groupby([table["source"], table["split"]]).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2, help="jumlah inti CPU yang boleh dipakai")
    parser.add_argument("--final", action="store_true", help="ukur juga data test dan test_unseen")
    args = parser.parse_args()

    splits = ["val", "test", "test_unseen"] if args.final else ["val"]
    images = load_images()
    images = images[images["split"].isin(splits)].reset_index(drop=True)
    backgrounds = load_backgrounds()
    backgrounds = backgrounds[backgrounds["split"].isin(splits)].reset_index(drop=True)
    is_onnx = args.weights.suffix == ".onnx"
    with Guard("evaluate_detector", cores=args.threads, need_gpu=args.device != "cpu") as guard:
        detector = OnnxDetector(args.weights, args.threads) if is_onnx else DocumentDetector(args.weights, args.image_size, args.device)
        found_in_images, found_in_background = (list(guard.map(lambda file: detector.find(read_image(file)), files)) for files in (images["file"], backgrounds["file"]))
    results = [compare(None if found is None else found.quad, true_quad(row)) | {
        "box_iou": 0.0 if found is None else box_iou(found.quad, true_quad(row)),
        "confidence": 0.0 if found is None else found.confidence,
        "lost_guess": np.nan if found is None else geometry.lost_percent(found.quad, row["width"], row["height"])}
        for found, row in zip(found_in_images, images.to_dict("records"))]
    table = pd.concat([images[[*KEYS, "cut_off"]], pd.DataFrame(results)], axis=1)
    backgrounds["confidence"] = [0.0 if found is None else found.confidence for found in found_in_background]
    alarms = false_alarms(table, backgrounds)
    groups = table.groupby(["source", "split"])
    by_split = groups.apply(summarise, include_groups=False).assign(box_map50_95=groups.apply(box_map, include_groups=False))
    print(by_split.round(3).to_string(), "\n\nGambar yang berhasil (IoU minimal 0,90):\n", compare_with_baseline(table).to_string(),
          "\n\nBagian gambar yang dianggap berisi dokumen:\n", alarms.round(3).to_string(),
          "\n\nDokumen terpotong:\n", cut_off_counts(table).to_string(), sep="")
    if args.final:
        name = f"detection_yolo_{args.weights.stem.removeprefix('detector_') if is_onnx else 'pytorch'}"  # setiap versi punya tabelnya sendiri
        by_condition = table[table["split"] == "test"].groupby(["source", "condition"]).apply(summarise, include_groups=False)
        table.round(6).to_csv(config.TABLES_DIR / f"{name}_per_image.csv", index=False)
        by_split.round(4).to_csv(config.TABLES_DIR / f"{name}.csv")
        by_condition.round(4).to_csv(config.TABLES_DIR / f"{name}_by_condition.csv")
        alarms.round(4).to_csv(config.TABLES_DIR / f"{name}_false_alarms.csv")
        cut_off_counts(table).to_csv(config.TABLES_DIR / f"{name}_cut_off.csv")


if __name__ == "__main__":
    main()
