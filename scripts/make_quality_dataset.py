"""Buat data kualitas foto dari foto yang bersih: baik, buram, silau, gelap, terlalu terang, dan gabungannya.

Khusus train, bahannya ditambah contoh asli: foto silau dan frame video yang sudah dilihat satu per satu.
Jalankan dari folder proyek: python -m scripts.make_quality_dataset
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from src import config, degrade
from src.evaluation import read_image
from src.guard import Guard, write_safely
from src.quality import DARK_UP_TO, LABELS, LIT_FROM, light_amount
from src.quality_evaluation import LABELS_DIR

VARIANTS = {"train": 8, "val": 4, "test": 4, "test_unseen": 4}
# Contoh asli yang hanya masuk ke train. Frame lembut: agak kabur tetapi nama dan nomornya masih terbaca. Frame tajam
# menjadi pasangan frame silau, supaya model tidak menyimpulkan bahwa video yang tajam pasti silau.
EXTRA_VARIANTS = {"glare_photo": 8, "glare_frame": 4, "soft_frame": 6, "sharp_frame": 4}
# Foto luar ruangan tidak dipakai karena sebagian punya pantulan langit asli, jadi belum tentu bersih.
CLEAN_CONDITIONS = ["table_background", "cloth_background", "keyboard_background", "text_background", "projective"]
MINIMUM_GLARE_AREA = 0.02


def load_material() -> pd.DataFrame:
    """Foto bersih dari semua bagian data, ditambah contoh asli untuk train."""
    photos = pd.read_csv(config.PROCESSED_DIR / "photos.csv")
    clean = photos[photos["condition"].isin(CLEAN_CONDITIONS)].assign(material="clean_photo")
    glare = photos[(photos["condition"] == "highlight") & (photos["split"] == "train")].assign(material="glare_photo")
    frames = pd.read_csv(LABELS_DIR / "train_frames.csv").merge(
        pd.read_csv(config.PROCESSED_DIR / "clips.csv"), on=["document_type", "number", "frame"], how="left", validate="one_to_one")
    if not (frames["split"] == "train").all():
        raise ValueError("train_frames.csv memuat frame yang tidak ada atau bukan bagian train")
    return pd.concat([clean, glare, frames], ignore_index=True)


def draw_recipe(rng: np.random.Generator, material: str = "clean_photo") -> dict:
    """Undi masalah dan kekuatannya. Daerah ragu-ragu di antara baik dan bermasalah sengaja tidak dibuat.

    light adalah cahaya akhirnya dibanding dokumen sejenis yang normal, sama seperti aturan untuk foto asli.
    """
    exposure, has_glare = str(rng.choice(["normal", "dark", "overexposed"], p=[0.55, 0.27, 0.18])), material.startswith("glare")
    if has_glare:  # pantulan asli tetap putih di foto gelap, jadi jumlah cahaya akhirnya tidak pasti
        exposure = "normal"
    # Foto terlalu terang tidak digabung dengan masalah lain. Tulisannya sudah hilang menjadi putih,
    # jadi buram dan silau di dalamnya tidak bisa dipastikan.
    blur, glare = (bool(value < 0.35) and exposure != "overexposed" for value in rng.random(2))
    recipe = {"blur": blur, "glare": glare or has_glare, "dark": exposure == "dark", "overexposed": exposure == "overexposed", "defocus": 0.0, "shake": 0.0}
    kind = "defocus" if rng.random() < 0.5 else "shake"
    ranges = {("defocus", True): (2.0, 4.5), ("defocus", False): (0.0, 0.9), ("shake", True): (11, 28), ("shake", False): (1, 4)}
    recipe[kind] = float(rng.uniform(*ranges[kind, blur]))
    if material == "soft_frame" and not blur:
        recipe[kind] = 0.0  # frame ini sudah agak kabur, ditambah sedikit saja bisa tidak terbaca lagi
    # Foto normal terang sampai 1,6 kali, seperti foto bersih di train. Untuk yang gelap, semua tingkat sama seringnya.
    low, high = {"normal": (LIT_FROM, 1.6), "dark": (0.06, DARK_UP_TO), "overexposed": (3.0, 7.0)}[exposure]
    recipe["light"] = float(rng.uniform(low, high) if exposure == "dark" else np.exp(rng.uniform(np.log(low), np.log(high))))
    # Bintik tidak boleh mengikuti kecerahan. Kalau foto gelap selalu lebih berbintik, model menghafal bintiknya.
    recipe["noise"] = float(rng.uniform(0.5, 5))
    recipe["jpeg_quality"] = int(rng.integers(75, 96))
    return recipe


def draw_glare(rng: np.random.Generator, image: np.ndarray) -> np.ndarray:
    """Pantulan yang menutup minimal 2% luas dokumen. Bagian yang memang sudah putih tidak dihitung."""
    not_white = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 215
    while True:
        mask = degrade.glare_mask(rng, *image.shape[:2], rng.uniform(0.04, 0.18), rng.uniform(0.7, 1.0))
        if ((mask > 0.5) & not_white).mean() >= MINIMUM_GLARE_AREA:
            return mask


def apply_recipe(image: np.ndarray, recipe: dict, photo_light: float, rng: np.random.Generator, material: str = "clean_photo") -> np.ndarray:
    """photo_light adalah cahaya foto aslinya dibanding dokumen sejenis yang normal."""
    has_glare = material.startswith("glare")
    if recipe["glare"] and not has_glare:  # foto silau asli sudah punya pantulannya sendiri
        image = degrade.add_glare(image, draw_glare(rng, image), rng.uniform())
    if recipe["shake"] > 1:
        image = degrade.shake(image, recipe["shake"], rng.uniform(0, np.pi))
    image = degrade.defocus(image, recipe["defocus"])
    image = degrade.expose(image, recipe["light"] / photo_light, headroom=4.0 if has_glare else 0.0)
    return degrade.add_noise(image, rng, recipe["noise"])


def light_of(file: str) -> float:
    cv2.setNumThreads(1)
    return light_amount(read_image(file))


def normal_light(photos: pd.DataFrame) -> pd.Series:
    """Cahaya normal setiap jenis dokumen, dari foto train. Jenis yang disisihkan tidak ada di train, jadi memakai fotonya sendiri."""
    return photos[photos["split"].isin(["train", "test_unseen"])].groupby("document_type")["light"].median()


def make_variants(row: dict) -> list[dict]:
    cv2.setNumThreads(1)
    image, material, results = read_image(row["rectified_file"]), row["material"], []
    numbers, name = [row["number"]], f"{row['document_type']}_{row['number']:02d}"
    if material.endswith("frame"):  # satu klip bisa menyumbang beberapa frame
        numbers, name = [row["number"], int(row["frame"])], f"{name}_{int(row['frame']):06d}"
    for variant in range(EXTRA_VARIANTS.get(material, VARIANTS[row["split"]])):
        rng = np.random.default_rng([config.SEED, config.DOCUMENT_TYPES.index(row["document_type"]), *numbers, variant])
        recipe = draw_recipe(rng, material)
        file = f"quality/{row['split']}/{name}_{variant}.jpg"
        made = cv2.cvtColor(apply_recipe(image, recipe, row["light"], rng, material), cv2.COLOR_RGB2BGR)
        data = cv2.imencode(".jpg", made, [cv2.IMWRITE_JPEG_QUALITY, recipe["jpeg_quality"]])[1]
        write_safely(config.PROCESSED_DIR / file, data.tobytes())
        results.append({key: row[key] for key in ("split", "document_type", "number", "condition", "material")} | {"variant": variant, "file": file} | recipe)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, config.MAX_WORKERS + 1), help="jumlah proses yang bekerja bersamaan")
    args = parser.parse_args()
    images = load_material()
    for split in VARIANTS:
        (config.PROCESSED_DIR / "quality" / split).mkdir(parents=True, exist_ok=True)
    with Guard("make_quality_dataset") as guard:
        images["light"] = list(guard.map(light_of, images["rectified_file"], args.workers))
        images["light"] /= images["document_type"].map(normal_light(images[images["material"] == "clean_photo"]))
        table = pd.DataFrame([r for rows in guard.map(make_variants, images.to_dict("records"), args.workers) for r in rows])
    table[LABELS] = table[LABELS].astype(int)
    write_safely(config.PROCESSED_DIR / "quality.csv", table.round(3).to_csv(index=False).encode("utf-8"))
    counts = table.groupby("split")[LABELS].sum()
    counts.insert(0, "images", table.groupby("split").size())
    counts["no_problem"] = (table[LABELS].sum(axis=1) == 0).groupby(table["split"]).sum()
    print(counts.to_string())
    print(f"\nBahan train:\n{table[table['split'] == 'train'].groupby('material')[LABELS].agg('mean').round(2).to_string()}")


if __name__ == "__main__":
    main()
