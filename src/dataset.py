"""Membaca foto MIDV-2020 beserta anotasinya, dan membagi data tanpa kebocoran."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src import config


def held_out_types() -> tuple[str, str]:
    """Satu kartu dan satu paspor yang tidak pernah dipakai saat training, dipilih acak dengan seed tetap."""
    rng = random.Random(config.SEED)
    return rng.choice(config.ID_CARD_TYPES), rng.choice(config.PASSPORT_TYPES)


def condition_of(number: int, source: str) -> tuple[str, str]:
    """Kondisi pemotretan dan jenis HP dari nomor dokumen, sesuai readme resmi."""
    table = {"photo": config.PHOTO_CONDITIONS, "clip": config.CLIP_CONDITIONS}[source]
    for first, last, condition, phone in table:
        if first <= number <= last:
            return condition, phone
    raise ValueError(f"Nomor dokumen di luar 0-99: {number}")


def split_of(document_type: str, number: int) -> str:
    """Bagian data untuk satu dokumen. Sumbernya (foto atau video) sengaja tidak ikut menentukan.

    Dokumen yang sama muncul di foto dan di video, jadi pembagiannya memakai nomor dokumen.
    Setiap kondisi menempati kelipatan 5 nomor, sehingga sisa bagi 5 membuat semua kondisi
    dan kedua HP terbagi 60/20/20 di setiap jenis dokumen.
    """
    if document_type in held_out_types():
        return "test_unseen"
    return {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}[number % 5]


def load_image(path: Path) -> np.ndarray:
    """Baca gambar RGB dalam posisi tegak.

    Foto Samsung disimpan menyamping dengan tanda rotasi EXIF, sedangkan titik anotasinya
    mengikuti posisi tegak. Tanpa koreksi ini labelnya meleset.
    """
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def read_quads(annotation_path: Path) -> dict[str, np.ndarray]:
    """Empat sudut dokumen per gambar, urut dari kiri atas searah jarum jam menurut isi dokumen."""
    items = json.loads(annotation_path.read_text(encoding="utf-8"))["_via_img_metadata"].values()
    quads = {}
    for item in items:
        found = [r["shape_attributes"] for r in item["regions"] if r["region_attributes"].get("field_name") == "doc_quad"]
        if len(found) != 1:
            raise ValueError(f"{annotation_path.name}/{item['filename']}: ada {len(found)} doc_quad, seharusnya 1")
        quad = np.column_stack([found[0]["all_points_x"], found[0]["all_points_y"]]).astype(np.float32)
        if quad.shape != (4, 2):
            raise ValueError(f"{annotation_path.name}/{item['filename']}: sudut dokumen bukan 4 titik")
        quads[item["filename"]] = quad
    return quads


def photo_index(photo_dir: Path = config.RAW_DIR / "photo") -> pd.DataFrame:
    """Satu baris per foto: lokasi file, sudut dokumen, kondisi, HP, dan bagian datanya."""
    rows = []
    for document_type in config.DOCUMENT_TYPES:
        for filename, quad in read_quads(photo_dir / "annotations" / f"{document_type}.json").items():
            number = int(Path(filename).stem)
            condition, phone = condition_of(number, "photo")
            rows.append({
                "document_type": document_type, "number": number, "condition": condition, "phone": phone,
                "split": split_of(document_type, number),
                "path": photo_dir / "images" / document_type / filename, "quad": quad,
            })
    return pd.DataFrame(rows).sort_values(["document_type", "number"], ignore_index=True)


def clip_index(clip_dir: Path = config.RAW_DIR / "clips") -> pd.DataFrame:
    """Satu baris per frame video, dengan kolom yang sama seperti photo_index ditambah nama frame."""
    rows = []
    for document_type in config.DOCUMENT_TYPES:
        for annotation_path in sorted((clip_dir / "annotations" / document_type).glob("*.json")):
            number = int(annotation_path.stem)
            condition, phone = condition_of(number, "clip")
            for filename, quad in read_quads(annotation_path).items():
                rows.append({
                    "document_type": document_type, "number": number, "condition": condition, "phone": phone,
                    "split": split_of(document_type, number), "frame": int(Path(filename).stem),
                    "path": clip_dir / "images" / document_type / annotation_path.stem / filename, "quad": quad,
                })
    return pd.DataFrame(rows).sort_values(["document_type", "number", "frame"], ignore_index=True)
