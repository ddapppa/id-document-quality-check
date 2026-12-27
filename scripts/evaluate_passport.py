"""Ukur pembaca data paspor pada foto asli, lewat layanan yang sama dengan aplikasinya.

Jalankan dari folder proyek: python -m scripts.evaluate_passport
Nomor dan kedua tanggal sudah dijaga angka pemeriksa di kode paspornya. Nama dan jenis kelamin dibandingkan dengan
data/labels/passport_names.csv, yang diketik AI (Claude) dari gambarnya, bukan oleh manusia.
Bawaannya hanya data val. Data uji dibuka sekali di akhir dengan menambahkan --final.
"""
import argparse
from dataclasses import asdict
import sys

import pandas as pd

from src import config, dataset
from src.guard import Guard
from src.quality_evaluation import LABELS_DIR

sys.path.insert(0, str(config.ROOT / "FastAPI"))
from app.core.config import Settings
from app.services.document_service import DocumentService

COUNTRIES = {"aze_passport": "AZE", "grc_passport": "GRC", "lva_passport": "LVA", "srb_passport": "SRB"}  # empat jenis yang punya kode
KEYS, TRUTH = ["document_type", "number"], ["surname", "given_names", "sex"]


def read(row: dict, service: DocumentService) -> dict:
    answer = service.check(row["path"].read_bytes())
    data = asdict(answer.passport) if answer.passport else {}
    return {"accepted": answer.accepted, "read": answer.passport is not None} | {f"{name}_guess": value for name, value in data.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=2, help="jumlah inti CPU yang boleh dipakai")
    parser.add_argument("--final", action="store_true", help="ukur juga data test dan test_unseen")
    args = parser.parse_args()

    photos = dataset.photo_index()
    photos = photos[photos["split"].isin(["val", "test", "test_unseen"] if args.final else ["val"])].reset_index(drop=True)
    with Guard("evaluate_passport", cores=args.threads) as guard:
        service = DocumentService(Settings(threads=args.threads))
        results = pd.DataFrame(guard.map(lambda row: read(row, service), photos.to_dict("records")))
    table = pd.concat([photos[["split", *KEYS, "condition", "phone"]], results], axis=1)
    table["has_code"] = table["document_type"].isin(COUNTRIES)
    table = table.merge(pd.read_csv(LABELS_DIR / "passport_names.csv")[[*KEYS, *TRUTH]], how="left", on=KEYS)
    same = pd.concat([table[name] == table[f"{name}_guess"] for name in TRUTH], axis=1).all(axis=1)
    table["correct"] = same & (table["nationality_guess"] == table["document_type"].map(COUNTRIES))
    result = table.assign(checked=table["accepted"] & table["surname"].notna()).groupby(["split", "has_code"]).agg(
        photos=("accepted", "size"), accepted=("accepted", "sum"), read=("read", "sum"), names_typed=("checked", "sum"), correct=("correct", "sum"))
    print(result.to_string(), "\n\n", table[table["accepted"] & table["has_code"] & ~table["correct"]].to_string(index=False), sep="")
    if args.final:
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        result.to_csv(config.TABLES_DIR / "passport.csv")
        table.to_csv(config.TABLES_DIR / "passport_per_image.csv", index=False)


if __name__ == "__main__":
    main()
