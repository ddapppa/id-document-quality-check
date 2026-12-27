"""Ukur pengaruh arah foto: dokumen tegak, menyamping, dan terbalik, tanpa dan dengan percobaan putar.

Jalankan dari folder proyek: python -m scripts.evaluate_rotation
Hampir semua dokumen di dataset tegak, jadi foto val sengaja diputar. Latar kosong ikut diputar untuk mengukur alarm palsu.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.detector import Detection
from src.evaluation import load_backgrounds, load_images, read_image, true_quad
from src.geometry import quad_iou
from src.guard import Guard
from src.inference import OnnxDetector, find_in_any_direction, turn_back


class Remembered:
    """Satu foto dalam empat arah hanya menghasilkan empat gambar, jadi YOLO cukup bekerja sekali untuk setiap gambar."""

    def __init__(self, detector: OnnxDetector) -> None:
        self.detector, self.answers = detector, {}

    def find(self, image: np.ndarray, minimum_confidence: float) -> Detection | None:
        key = hash(image.tobytes())
        if key not in self.answers:
            self.answers[key] = self.detector.find(image, 0.0)
        found = self.answers[key]
        return found if found.confidence >= minimum_confidence else None


def try_directions(row: dict, detector: OnnxDetector, minimum_confidence: float) -> list[dict]:
    """Hasil satu gambar pada empat arah, dengan satu percobaan dan dengan percobaan putar."""
    image, detector, rows = read_image(row["file"]), Remembered(detector), []
    height, width = image.shape[:2]
    for turns in range(4):
        turned = np.ascontiguousarray(np.rot90(image, turns))
        for method, found in (("once", detector.find(turned, minimum_confidence)), ("any_direction", find_in_any_direction(turned, detector, minimum_confidence))):
            answer = {"source": row["source"], "degrees": turns * 90, "method": method, "found": found is not None, "precise": False, "upright": False}
            if found is not None and row["source"] != "background":
                quad, truth = turn_back(found.quad, turns, width, height), true_quad(row)
                order = np.argmin([np.linalg.norm(np.roll(quad, k, axis=0) - truth, axis=1).mean() for k in range(4)])
                answer |= {"precise": quad_iou(quad, truth) >= 0.90, "upright": order == 0}
            rows.append(answer)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=config.MODELS_DIR / "onnx" / "detector_fp32.onnx")
    parser.add_argument("--minimum-confidence", type=float, default=0.50, help="keyakinan YOLO minimal, dipilih dari data val")
    parser.add_argument("--threads", type=int, default=2, help="jumlah inti CPU yang boleh dipakai")
    args = parser.parse_args()
    images, backgrounds = load_images(), load_backgrounds()
    items = pd.concat([images[(images["split"] == "val") & (images["source"] == "photo")], backgrounds[backgrounds["split"] == "val"]])
    with Guard("evaluate_rotation", cores=args.threads) as guard:
        detector = OnnxDetector(args.weights, args.threads)
        table = pd.DataFrame(sum(guard.map(lambda row: try_directions(row, detector, args.minimum_confidence), items.to_dict("records")), []))
    is_photo, keys = table["source"] == "photo", ["degrees", "method"]
    result = table[is_photo].groupby(keys).agg(photos=("found", "size"), found=("found", "sum"), precise=("precise", "sum"), upright=("upright", "sum"))
    result = result.join(table[~is_photo].groupby(keys).agg(backgrounds=("found", "size"), false_alarms=("found", "sum")))
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.TABLES_DIR / "rotation.csv")
    print(result.to_string())


if __name__ == "__main__":
    main()
