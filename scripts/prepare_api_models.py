"""Siapkan model untuk aplikasi: salin kedua model ONNX ke FastAPI/app/ml, lalu tulis batas nilainya.

Jalankan dari folder proyek setelah export_onnx: python -m scripts.prepare_api_models
Bawaannya versi FP32. Di Ryzen 5 5600 kecepatannya setara dengan INT8, sedangkan sudutnya lebih tepat.
"""
import argparse
import hashlib
import json

from scripts.evaluate_quality import SUMMARY
from src import config
from src.guard import write_safely

SOURCE, TARGET = config.MODELS_DIR / "onnx", config.ROOT / "FastAPI" / "app" / "ml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--minimum-confidence", type=float, default=0.50, help="keyakinan YOLO minimal, dipilih dari data val")
    args = parser.parse_args()
    TARGET.mkdir(exist_ok=True)
    fingerprints = []
    for name in ("detector", "quality"):
        data = (SOURCE / f"{name}_{args.version}.onnx").read_bytes()
        write_safely(TARGET / f"{name}.onnx", data)
        fingerprints.append(hashlib.sha256(data).hexdigest()[:12])
    settings = {"model_version": "-".join([args.version, *fingerprints]),  # sidik jari kedua model, sama seperti di catatan hasil akhir
                "minimum_confidence": args.minimum_confidence,
                "quality_thresholds": json.loads(SUMMARY.read_text(encoding="utf-8"))["thresholds"]}
    write_safely(TARGET / "settings.json", (json.dumps(settings, indent=2) + "\n").encode("utf-8"))
    print(f"{TARGET}\n{json.dumps(settings, indent=2)}")


if __name__ == "__main__":
    main()
