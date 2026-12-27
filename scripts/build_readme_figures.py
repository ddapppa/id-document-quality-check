"""Buat gambar berbahasa Inggris untuk README, dari tabel hasil akhir dan beberapa gambar uji.

Jalankan dari folder proyek setelah prepare_api_models: python -m scripts.build_readme_figures
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from src import config, dataset, geometry, plots
from src.inference import OnnxDetector, OnnxQuality, check_document

MODEL_DIR = config.ROOT / "FastAPI" / "app" / "ml"
TESTS = {"test": "known types", "test_unseen": "new types"}
PROBLEMS = {"glare": "glare", "dark": "too dark", "blur": "blurred", "overexposed": "too bright"}

# (jenis dokumen, nomor, frame video atau None untuk foto). Semuanya dari data uji.
EXAMPLES = (("esp_id", 34, None), ("svk_id", 64, None), ("grc_passport", 79, None), ("srb_passport", 59, 133))


def save(figure: plt.Figure, file: str) -> None:
    figure.savefig(config.FIGURES_DIR / file, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(file, "selesai")


def read_table(name: str) -> pd.DataFrame:
    table = pd.read_csv(config.TABLES_DIR / f"{name}.csv")
    return table[table["split"].isin(TESTS)]


def overview() -> None:
    """Keputusan, foto, dan dokumen yang sudah diluruskan, dengan model dan batas yang sama seperti di aplikasi."""
    settings = json.loads((MODEL_DIR / "settings.json").read_text(encoding="utf-8"))
    detector, quality = OnnxDetector(MODEL_DIR / "detector.onnx", threads=2), OnnxQuality(MODEL_DIR / "quality.onnx", threads=2)
    photos, clips = dataset.photo_index(), dataset.clip_index()
    figure, axes = plt.subplots(2, len(EXAMPLES), figsize=(13, 7.6), height_ratios=[1.85, 1])
    for (photo_axis, document_axis), (document_type, number, frame) in zip(axes.T, EXAMPLES):
        images = photos if frame is None else clips[clips["frame"] == frame]
        path = images[(images["document_type"] == document_type) & (images["number"] == number)].iloc[0]["path"]
        image = dataset.load_image(path)
        report = check_document(image, detector, quality, settings["minimum_confidence"])
        problems = [name for label, name in PROBLEMS.items() if report.scores[label] > settings["quality_thresholds"][label]]
        problems += ["cut off"] if report.lost_percent > config.CUT_OFF_FROM_PERCENT else []

        # Foto dipotong menjadi 4:5 di sekitar dokumen supaya dokumennya cukup besar untuk dilihat
        height = round(image.shape[1] * 1.25)
        top = int(min(max(report.quad[:, 1].mean() - height / 2, 0), image.shape[0] - height))
        shown = geometry.shrink(image[top:top + height], 900)
        plots.show_photo(photo_axis, shown)
        plots.draw_quad(photo_axis, (report.quad - [0, top]) * (shown.shape[1] / image.shape[1]))
        plots.show_photo(document_axis, report.document)
        mark, color, text = ("✗", plots.ORANGE, f"Retake: {', '.join(problems)}") if problems else ("✓", plots.GREEN, "Accepted")
        photo_axis.text(0, 1.025, mark, transform=photo_axis.transAxes, color=color, fontsize=20, fontweight="bold")
        photo_axis.text(0.1, 1.03, text, transform=photo_axis.transAxes, fontsize=15)
        document_axis.set_anchor("N")
    figure.tight_layout(h_pad=0.4, w_pad=0.8)
    save(figure, "readme_overview.jpg")


def detection() -> None:
    order = [("photo", "test"), ("photo", "test_unseen"), ("clip", "test"), ("clip", "test_unseen")]
    counts = [read_table(name) for name in ("detection_baseline_per_image", "detection_yolo_fp32_per_image")]
    counts[0] = counts[0][counts[0]["version"] == "improved"]
    hits = [(table["iou"] >= 0.90).groupby([table["source"], table["split"]]).sum().loc[order] for table in counts]
    images = counts[1].groupby(["source", "split"]).size().loc[order]
    names = [f"{'Photos' if source == 'photo' else 'Video frames'}, {TESTS[split]} ({images[source, split]})" for source, split in order]
    figure, axis = plt.subplots(figsize=(8.5, 4.4))
    plots.paired_bars(axis, names, hits[0] / images * 100, hits[1] / images * 100,
                      [(plots.percent(a, n, "."), plots.percent(b, n, ".")) for a, b, n in zip(*hits, images)], ("OpenCV baseline", "YOLO"))
    axis.set(xlim=(0, 112), xticks=range(0, 101, 25))
    axis.set_xlabel("Images with all four corners in the right place (%)")
    plots.legend_above(axis, "YOLO gets the corners right in almost every test image, even for new document types")
    save(figure, "readme_detection.png")


def quality() -> None:
    rows = [("glare", "real_photo", "Glare (photos)"), ("dark", "real_photo", "Too dark (photos)"), ("blur", "real_frame", "Blurred (video frames)")]
    keys = [(label, source) for label, source, _ in rows]
    rule, model = (read_table(name).groupby(["label", "source"])[["images", "problems", "found", "false_alarms"]].sum().loc[keys] for name in ("quality_baseline", "quality_fp32"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for axis, column, of, title in ((axes[0], "found", model["problems"], "Bad photos that were found"),
                                    (axes[1], "false_alarms", model["images"] - model["problems"], "Good photos wrongly called bad")):
        plots.paired_bars(axis, [name for *_, name in rows], rule[column] / of * 100, model[column] / of * 100,
                          [(f"{a} of {n}", f"{b} of {n}") for a, b, n in zip(rule[column], model[column], of)], ("Simple rule", "Model"))
        axis.set(xlim=(0, 122), xticks=range(0, 101, 25))
        axis.set_xlabel("Percent")
        plots.legend_above(axis, title)
    figure.tight_layout()
    save(figure, "readme_quality.png")


def main() -> None:
    plots.apply_style()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    overview()
    detection()
    quality()


if __name__ == "__main__":
    main()
