"""Ubah kedua model menjadi ONNX, lalu buat versi INT8-nya untuk dibandingkan.

INT8 menyimpan angka di dalam model sebagai bilangan bulat 8 bit, bukan 32 bit, sehingga filenya jauh lebih kecil.
Rentang nilainya ditentukan dari 200 gambar training (kalibrasi). Tidak semua lapisan diubah, lihat SCHEMES.

Jalankan dari folder proyek: python -m scripts.export_onnx detector    (atau: quality)
Hasilnya di models/onnx: <nama>_fp32.onnx dan <nama>_int8.onnx.
"""
import argparse
import json
from pathlib import Path
import tempfile
from unittest import mock

import numpy as np
import onnxruntime

from src import config
from src.evaluation import load_images, read_image
from src.guard import Guard
from src.inference import open_session, to_square

ONNX_DIR = config.MODELS_DIR / "onnx"
CALIBRATION_IMAGES = 200

# Untuk setiap model: jenis lapisan yang menjadi INT8, dan blok yang tetap FP32.
# Semua kanal keluaran satu lapisan memakai skala INT8 yang sama. Di lapisan pertama model kualitas, satu kanal bernilai
# sampai 249, jadi satu langkah INT8 sebesar 1,84. Sebaran 14 dari 16 kanal lebih kecil dari itu sehingga isinya hilang,
# dan silau asli yang ditemukan turun dari 17 menjadi 1. Blok awal hanya punya sedikit bobot, jadi filenya tetap kecil.
# Pada detektor, blok awal yang tetap FP32 tidak mengubah ketepatan, tetapi lebih cepat. Lapisan akhirnya tidak diubah,
# karena keluarannya mencampur koordinat (0-640) dengan keyakinan (0-1).
SCHEMES = {"detector": (["Conv"], [f"/model.{block}/" for block in range(4)]),
           "quality": (["Conv", "Gemm"], [f"/features.{block}/" for block in range(5)])}


def detector_inputs(size: int):
    from src.detector import add_padding

    images = load_images()
    for file in images.loc[images["split"] == "train", "file"].sample(CALIBRATION_IMAGES, random_state=config.SEED):
        yield to_square(add_padding(read_image(file))[0], size)[0].transpose(2, 0, 1)[None].astype(np.float32) / 255


def quality_inputs(size: tuple[int, int]):
    import pandas as pd

    from src.quality_model import to_input

    images = pd.read_csv(config.PROCESSED_DIR / "quality.csv")
    for file in images.loc[images["split"] == "train", "file"].sample(CALIBRATION_IMAGES, random_state=config.SEED):
        yield to_input(read_image(file), size)[None]


def export_detector(weights: Path, target: Path):
    import onnx

    from src.detector import DocumentDetector

    model = DocumentDetector(weights).model
    made = model.export(format="onnx", imgsz=640, simplify=False, device="cpu", verbose=False)
    exported = onnx.load(made)
    Path(made).unlink()
    # Keterangan bawaannya memuat lokasi folder di komputer ini dan jam ekspor, jadi yang disimpan hanya pembuat dan lisensinya.
    kept = [item for item in exported.metadata_props if item.key in ("author", "version", "license")]
    del exported.metadata_props[:]
    exported.metadata_props.extend(kept)
    onnx.save(exported, target)
    return detector_inputs(640)


def export_quality(weights: Path, target: Path):
    import torch

    from src.quality_model import build_model

    saved = torch.load(weights, weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(saved["model"])
    width, height = saved["size"]
    torch.onnx.export(model.eval(), torch.zeros(1, 3, height, width), target, input_names=["document"], output_names=["logits"],
                      opset_version=18, dynamo=False)
    return quality_inputs((width, height))


class FewThreads(onnxruntime.SessionOptions):
    """Bawaannya satu thread untuk setiap inti CPU, termasuk inti yang tidak boleh dipakai.

    Thread sebanyak itu berebut 2 inti, dan kalibrasi beberapa detik menjadi hampir 5 menit.
    """

    def __init__(self) -> None:
        super().__init__()
        self.intra_op_num_threads = 2


def quantize(source: Path, target: Path, inputs, guard: Guard, kinds: list[str], keep_float: list[str]) -> None:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    name = open_session(source, threads=1).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def get_next(self):
            guard.check()
            batch = next(inputs, None)
            return None if batch is None else {name: batch}

    with tempfile.TemporaryDirectory() as folder, mock.patch.object(onnxruntime, "SessionOptions", FewThreads):
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(source, prepared)
        kept = [node.name for node in onnx.load(prepared).graph.node if any(block in node.name for block in keep_float)]
        # reduce_range: tanpa instruksi VNNI, hitungan 8 bit penuh bisa meluap pada CPU seperti Ryzen 5 5600.
        quantize_static(prepared, target, Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=kinds, nodes_to_exclude=kept,
                        per_channel=True, reduce_range=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["detector", "quality"])
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    folder = config.MODELS_DIR / args.model
    default = {"detector": folder / "yolo26n_pose" / "weights" / "best.pt", "quality": folder / "mobilenet_v3_small" / "best.pt"}[args.model]
    weights = args.weights or default
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    full, small = (ONNX_DIR / f"{args.model}_{kind}.onnx" for kind in ("fp32", "int8"))
    with Guard("export_onnx") as guard:
        inputs = {"detector": export_detector, "quality": export_quality}[args.model](weights, full)
        quantize(full, small, inputs, guard, *SCHEMES[args.model])
    print(json.dumps({path.name: f"{path.stat().st_size / 1e6:.1f} MB" for path in (full, small)}, indent=2))


if __name__ == "__main__":
    main()
