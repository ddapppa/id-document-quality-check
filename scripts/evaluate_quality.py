"""Ukur model kualitas foto versi ONNX dengan penilaian yang sama seperti aturan sederhana.

Jalankan dari folder proyek: python -m scripts.evaluate_quality --weights models/onnx/quality_int8.onnx
Batas nilainya diambil dari hasil training, jadi versi FP32 dan INT8 dinilai dengan batas yang sama.
Bawaannya hanya data val. Data uji dibuka sekali di akhir dengan menambahkan --final.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src import config
from src.evaluation import read_image
from src.guard import Guard
from src.inference import OnnxQuality
from src.quality_evaluation import load_labels, measure_labels

SUMMARY = config.MODELS_DIR / "quality" / "mobilenet_v3_small" / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=SUMMARY, help="ringkasan training yang berisi batas nilainya")
    parser.add_argument("--threads", type=int, default=2, help="jumlah inti CPU yang boleh dipakai")
    parser.add_argument("--final", action="store_true", help="ukur juga data test dan test_unseen")
    args = parser.parse_args()

    thresholds = json.loads(args.summary.read_text(encoding="utf-8"))["thresholds"]
    table = load_labels(["val", "test", "test_unseen"] if args.final else ["val"])
    with Guard("evaluate_quality", cores=args.threads) as guard:
        model = OnnxQuality(args.weights, args.threads)
        scores = pd.DataFrame(guard.map(lambda file: model.score(read_image(file)), table["file"]))
    table = pd.concat([table, scores.add_prefix("score_")], axis=1)
    result = measure_labels(table, thresholds)
    print(result.round(3).to_string())
    if args.final:
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        result.round(4).to_csv(config.TABLES_DIR / f"{args.weights.stem}.csv")
        table.round(6).to_csv(config.TABLES_DIR / f"{args.weights.stem}_per_image.csv", index=False)


if __name__ == "__main__":
    main()
