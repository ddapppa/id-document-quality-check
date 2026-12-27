"""Ukur alur lengkap: foto asli, YOLO, dokumen diluruskan, lalu model kualitas.

Jalankan dari folder proyek: python -m scripts.evaluate_pipeline --version fp32
Di evaluate_quality dokumennya diluruskan dengan sudut yang benar. Di sini sudutnya tebakan YOLO, jadi kesalahan YOLO ikut terhitung.
Bawaannya hanya data val. Data uji dibuka sekali di akhir dengan menambahkan --final.
Angka akhir diukur sebelum percobaan putar dipasang. Tambahkan --any-direction untuk mengukur aplikasi yang sekarang.
"""
import argparse
import json

import pandas as pd

from scripts.evaluate_quality import SUMMARY
from src import config, dataset, geometry
from src.guard import Guard
from src.inference import OnnxDetector, OnnxQuality, check_document
from src.quality import LABELS
from src.quality_evaluation import LABELS_DIR, measure_labels

ONNX_DIR = config.MODELS_DIR / "onnx"


def load_real_images(splits: list[str]) -> pd.DataFrame:
    """Foto dan frame video asli yang kualitasnya sudah dilabeli, beserta lokasi file aslinya."""
    photos = dataset.photo_index().merge(pd.read_csv(LABELS_DIR / "quality_photos.csv")[["document_type", "number", *LABELS]])
    frames = dataset.clip_index().merge(pd.read_csv(LABELS_DIR / "quality_frames.csv")[["document_type", "number", "frame", "blur"]])
    table = pd.concat([photos.assign(source="real_photo", frame=-1), frames.assign(source="real_frame")], ignore_index=True)
    return table[table["split"].isin(splits)].reset_index(drop=True)


def judge(row: dict, detector: OnnxDetector, quality: OnnxQuality, minimum_confidence: float, any_direction: bool) -> dict:
    """Hasil alur lengkap untuk satu gambar. Dokumen yang tidak ditemukan tidak mendapat nilai kualitas."""
    image = dataset.load_image(row["path"])
    report = check_document(image, detector, quality, minimum_confidence, any_direction)
    if report is None:
        return {"found": False, "iou": 0.0, "right_shape": False}
    return {"found": True, "iou": geometry.quad_iou(report.quad, row["quad"]), "confidence": report.confidence,
            "right_shape": report.document.shape[1::-1] == config.RECTIFIED_SIZE[row["document_type"]],
            "lost_percent": report.lost_percent} | {f"score_{label}": value for label, value in report.scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--minimum-confidence", type=float, default=0.50, help="keyakinan YOLO minimal, dipilih dari data val")
    parser.add_argument("--any-direction", action="store_true", help="coba putar foto kalau YOLO belum yakin, seperti di aplikasi")
    parser.add_argument("--threads", type=int, default=2, help="jumlah inti CPU yang boleh dipakai")
    parser.add_argument("--final", action="store_true", help="ukur juga data test dan test_unseen")
    args = parser.parse_args()

    thresholds = json.loads(SUMMARY.read_text(encoding="utf-8"))["thresholds"]
    images = load_real_images(["val", "test", "test_unseen"] if args.final else ["val"])
    with Guard("evaluate_pipeline", cores=args.threads) as guard:
        detector, quality = OnnxDetector(ONNX_DIR / f"detector_{args.version}.onnx", args.threads), OnnxQuality(ONNX_DIR / f"quality_{args.version}.onnx", args.threads)
        results = pd.DataFrame(guard.map(lambda row: judge(row, detector, quality, args.minimum_confidence, args.any_direction), images.to_dict("records")))
    table = pd.concat([images.drop(columns=["path", "quad"]), results], axis=1)
    result = measure_labels(table, thresholds)
    location = table.assign(precise=table["iou"] >= 0.90).groupby(["source", "split"]).agg(
        images=("found", "size"), found=("found", "sum"), iou_at_least_90=("precise", "sum"), right_shape=("right_shape", "sum"))
    print(location.to_string(), "\n\n", result.round(3).to_string(), sep="")
    if args.final:
        name = f"pipeline_{args.version}{'_any_direction' if args.any_direction else ''}"
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        location.to_csv(config.TABLES_DIR / f"{name}_location.csv")
        result.round(4).to_csv(config.TABLES_DIR / f"{name}_quality.csv")
        table.round(6).to_csv(config.TABLES_DIR / f"{name}_per_image.csv", index=False)


if __name__ == "__main__":
    main()
