"""Penilaian kualitas foto. Dipakai bersama oleh baseline dan model supaya perbandingannya adil."""
import numpy as np
import pandas as pd

from src import config
from src.quality import LABELS

LABELS_DIR = config.ROOT / "data" / "labels"


def load_labels(splits: list[str]) -> pd.DataFrame:
    """Data buatan, foto asli, dan frame video asli dalam satu tabel. Label kosong berarti ragu."""
    made = pd.read_csv(config.PROCESSED_DIR / "quality.csv").assign(source="made")
    photos = pd.read_csv(LABELS_DIR / "quality_photos.csv").rename(columns={"rectified_file": "file"}).assign(source="real_photo")
    frames = pd.read_csv(LABELS_DIR / "quality_frames.csv").rename(columns={"rectified_file": "file"}).assign(source="real_frame")
    columns = ["source", "split", "document_type", "number", "condition", "file", *LABELS]
    table = pd.concat([part.reindex(columns=columns) for part in (made, photos, frames)], ignore_index=True)
    return table[table["split"].isin(splits)].reset_index(drop=True)


def best_threshold(truth: pd.Series, score: pd.Series) -> float:
    """Batas nilai dengan F1 tertinggi. Dipilih di tengah dua nilai yang bersebelahan."""
    order = np.argsort(-score.to_numpy(), kind="stable")
    ranked, sorted_score = truth.to_numpy(float)[order], score.to_numpy(float)[order]
    hits, chosen = np.cumsum(ranked), np.arange(1, len(ranked) + 1)
    f1 = 2 * hits / (chosen + ranked.sum())
    f1[:-1][sorted_score[:-1] == sorted_score[1:]] = -1  # nilai kembar tidak bisa dipisahkan
    best = int(np.argmax(f1))
    return float(sorted_score[best] if best + 1 == len(ranked) else (sorted_score[best] + sorted_score[best + 1]) / 2)


def choose_thresholds(table: pd.DataFrame) -> dict[str, float]:
    """Batas nilai setiap masalah, dari semua gambar val yang labelnya pasti: buatan maupun asli."""
    thresholds = {}
    for label in LABELS:
        known = table[(table["split"] == "val") & table[label].notna()]
        thresholds[label] = best_threshold(known[label], known[f"score_{label}"])
    return thresholds


def measure_labels(table: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Precision, recall, dan F1 per masalah. Kolom score_<label> berisi nilai model."""
    rows = []
    for (source, split), group in table.groupby(["source", "split"]):
        for label in LABELS:
            known = group[group[label].notna()]
            truth, guess = known[label] == 1, known[f"score_{label}"] > thresholds[label]
            if len(known) == 0:
                continue
            hit, wrong, missed = int((truth & guess).sum()), int((~truth & guess).sum()), int((truth & ~guess).sum())
            rows.append({"source": source, "split": split, "label": label, "images": len(known), "problems": int(truth.sum()),
                         "found": hit, "missed": missed, "false_alarms": wrong,
                         "precision": hit / (hit + wrong) if hit + wrong else np.nan,
                         "recall": hit / (hit + missed) if hit + missed else np.nan,
                         "f1": 2 * hit / (2 * hit + wrong + missed) if hit + missed else np.nan})
    return pd.DataFrame(rows).set_index(["source", "split", "label"])
