"""Tulis kunci jawaban kualitas untuk foto dan frame video asli ke data/labels/.

Buram, silau, dan terlalu terang diperiksa dengan melihat gambarnya satu per satu oleh AI (Claude), BUKAN manusia,
sebelum ada model kualitas yang dilatih. Gelap dihitung dari jumlah cahaya dibanding dokumen sejenis.
Label kosong berarti ragu dan tidak ikut dihitung. Aturannya ada di notebooks/00_problem_definition.md.

Jalankan dari folder proyek: python -m scripts.label_real_images
"""
import cv2
import numpy as np
import pandas as pd

from src import config, dataset
from src.evaluation import read_image
from src.geometry import rectify
from src.guard import Guard, write_safely
from src.quality import DARK_UP_TO, LABELS, LIT_FROM, light_amount

LABELS_DIR = config.ROOT / "data" / "labels"

# Semua foto berkondisi highlight terlihat silau. Di luar itu, hanya foto ini yang silau:
GLARE_ELSEWHERE = [
    ("lva_passport", 43),
]
# Pantulannya tipis, atau hanya mengenai bagian kosong:
GLARE_UNSURE = [
    ("alb_id", 6), ("alb_id", 41), ("alb_id", 46), ("alb_id", 47), ("alb_id", 48), ("alb_id", 49), ("alb_id", 77), ("alb_id", 84), ("alb_id", 85),
    ("aze_passport", 70), ("aze_passport", 73), ("grc_passport", 79), ("lva_passport", 34), ("lva_passport", 48), ("lva_passport", 49),
    ("rus_internalpassport", 43), ("rus_internalpassport", 48), ("rus_internalpassport", 49), ("rus_internalpassport", 84), ("srb_passport", 99),
    ("svk_id", 49),
]
# Wajahnya hampir putih, tetapi tulisannya jelas:
OVEREXPOSED_UNSURE = [
    ("svk_id", 59),
]
# Frame video (jenis, nomor, frame) dari 192 calon paling tidak tajam menurut scripts/find_blurry_frames.py, paling
# banyak 2 per klip. Yang pertama nama atau nomornya sulit dibaca, yang kedua kurang tajam tetapi masih terbaca.
# Calon yang meragukan tidak dicantumkan.
BLURRED_FRAMES = [
    ("alb_id", 51, 235), ("alb_id", 59, 277), ("alb_id", 64, 61), ("alb_id", 72, 157), ("alb_id", 74, 91), ("alb_id", 75, 265), ("alb_id", 76, 217),
    ("alb_id", 80, 253), ("alb_id", 83, 163), ("alb_id", 83, 295), ("alb_id", 87, 37), ("alb_id", 88, 283), ("aze_passport", 56, 145),
    ("aze_passport", 56, 259), ("aze_passport", 57, 259), ("aze_passport", 58, 61), ("aze_passport", 70, 109), ("aze_passport", 71, 199),
    ("aze_passport", 71, 361), ("aze_passport", 76, 205), ("aze_passport", 77, 349), ("aze_passport", 78, 133), ("aze_passport", 79, 109),
    ("aze_passport", 79, 247), ("aze_passport", 82, 379), ("aze_passport", 85, 37), ("aze_passport", 89, 337), ("esp_id", 74, 103),
    ("esp_id", 78, 313), ("esp_id", 78, 541), ("esp_id", 79, 253), ("esp_id", 84, 73), ("esp_id", 88, 109), ("est_id", 74, 295), ("est_id", 74, 379),
    ("est_id", 89, 43), ("est_id", 93, 85), ("fin_id", 73, 541), ("grc_passport", 8, 157), ("grc_passport", 58, 319), ("grc_passport", 74, 133),
    ("grc_passport", 88, 31), ("grc_passport", 89, 85), ("grc_passport", 89, 199), ("rus_internalpassport", 38, 157), ("srb_passport", 58, 337),
    ("srb_passport", 59, 133), ("srb_passport", 73, 577), ("srb_passport", 84, 313), ("srb_passport", 84, 469), ("srb_passport", 94, 25),
    ("srb_passport", 94, 157), ("svk_id", 74, 229), ("svk_id", 89, 127), ("svk_id", 89, 217), ("svk_id", 93, 91), ("svk_id", 93, 205),
    ("svk_id", 94, 25),
]
READABLE_FRAMES = [
    ("alb_id", 70, 115), ("alb_id", 75, 529), ("aze_passport", 20, 55), ("aze_passport", 23, 295), ("aze_passport", 26, 247),
    ("aze_passport", 28, 289), ("aze_passport", 33, 91), ("aze_passport", 49, 133), ("aze_passport", 61, 31), ("aze_passport", 73, 373),
    ("aze_passport", 75, 211), ("aze_passport", 78, 67), ("aze_passport", 82, 277), ("aze_passport", 84, 109), ("aze_passport", 87, 133),
    ("est_id", 28, 253), ("est_id", 54, 139), ("est_id", 54, 283), ("fin_id", 43, 259), ("fin_id", 44, 25), ("fin_id", 53, 331), ("fin_id", 63, 61),
    ("fin_id", 74, 511), ("grc_passport", 68, 199), ("grc_passport", 69, 133), ("grc_passport", 83, 349), ("lva_passport", 29, 205),
    ("lva_passport", 83, 445), ("lva_passport", 89, 445), ("rus_internalpassport", 54, 97), ("rus_internalpassport", 59, 289),
    ("rus_internalpassport", 79, 223), ("srb_passport", 44, 223), ("srb_passport", 79, 331), ("srb_passport", 83, 115), ("svk_id", 73, 259),
    ("svk_id", 73, 355), ("svk_id", 78, 127), ("svk_id", 83, 217),
]


def write_labels(guard: Guard) -> None:
    photos = pd.read_csv(config.PROCESSED_DIR / "photos.csv")
    photos["light"] = list(guard.map(lambda file: light_amount(read_image(file)), photos["rectified_file"]))
    normal = photos[~photos["condition"].isin(["highlight", "low_light", "outdoor"])]
    photos["light"] /= photos["document_type"].map(normal.groupby("document_type")["light"].median())
    photos = photos[photos["split"] != "train"].copy()
    keys = pd.Series(list(zip(photos["document_type"], photos["number"])), index=photos.index)
    photos["blur"] = 0.0  # 28 foto yang paling tidak tajam pun masih terbaca
    photos["glare"] = ((photos["condition"] == "highlight") | keys.isin(GLARE_ELSEWHERE)).astype(float).mask(keys.isin(GLARE_UNSURE))
    photos["dark"] = pd.Series(np.where(photos["light"] <= DARK_UP_TO, 1.0, 0.0), index=photos.index).mask(photos["light"].between(DARK_UP_TO, LIT_FROM, inclusive="neither"))
    photos["overexposed"] = pd.Series(0.0, index=photos.index).mask(keys.isin(OVEREXPOSED_UNSURE))
    photos[LABELS] = photos[LABELS].astype("Int64")
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["split", "document_type", "number", "condition", "phone", "rectified_file", *LABELS, "light"]
    write_safely(LABELS_DIR / "quality_photos.csv", photos[columns].round({"light": 3}).to_csv(index=False).encode("utf-8"))

    index = dataset.clip_index().set_index(["document_type", "number", "frame"]).sort_index()
    (config.PROCESSED_DIR / "real_frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for key in BLURRED_FRAMES + READABLE_FRAMES:
        guard.check()
        source, file = index.loc[key], f"real_frames/{key[0]}_{key[1]:02d}_{key[2]:06d}.jpg"
        document = rectify(dataset.load_image(source["path"]), source["quad"], *config.RECTIFIED_SIZE[key[0]])
        encoded = cv2.imencode(".jpg", cv2.cvtColor(document, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        write_safely(config.PROCESSED_DIR / file, encoded.tobytes())
        rows.append({"split": source["split"], "document_type": key[0], "number": key[1], "frame": key[2], "condition": source["condition"],
                     "phone": source["phone"], "rectified_file": file, "blur": int(key in BLURRED_FRAMES)})
    frames = pd.DataFrame(rows)
    write_safely(LABELS_DIR / "quality_frames.csv", frames.to_csv(index=False).encode("utf-8"))

    for name in LABELS:
        counts = photos.groupby("split")[name].value_counts(dropna=False).unstack(fill_value=0)
        print(f"{name}: " + "; ".join(f"{split} " + ", ".join(f"{'ragu' if pd.isna(value) else value}={count}" for value, count in row.items()) for split, row in counts.iterrows()))
    print("frame buram:", frames.groupby(["split", "blur"]).size().to_dict())


def main() -> None:
    with Guard("label_real_images") as guard:
        write_labels(guard)


if __name__ == "__main__":
    main()
