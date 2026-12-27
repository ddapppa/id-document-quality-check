"""Gaya grafik yang sama untuk semua notebook."""
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b9c0"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

CONDITION_LABELS = {
    "projective": "Miring", "text_background": "Latar teks", "keyboard_background": "Latar keyboard",
    "table_background": "Latar meja", "cloth_background": "Latar kain", "outdoor": "Luar ruangan",
    "highlight": "Pantulan cahaya", "low_light": "Cahaya redup",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    })


def draw_quad(axis: plt.Axes, quad: np.ndarray, color: str = GREEN, width: float = 2.5) -> None:
    """Gambar garis tepi dokumen dan tandai sudut pertamanya."""
    closed = np.vstack([quad, quad[:1]])
    axis.plot(closed[:, 0], closed[:, 1], color=color, linewidth=width, solid_joinstyle="round")
    axis.plot(*quad[0], marker="o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=1.5)


def show_photo(axis: plt.Axes, image: np.ndarray, title: str = "") -> None:
    axis.imshow(image)
    axis.set_xlim(0, image.shape[1])
    axis.set_ylim(image.shape[0], 0)
    axis.set_title(title, fontsize=10)
    axis.axis("off")


def percent(hits: float, total: float, decimal: str = ",") -> str:
    """Persentase dengan satu angka di belakang koma, dibulatkan seperti biasa (0,05 naik)."""
    value = int(1000 * hits / total + 0.5) / 10
    return f"{value:g}%".replace(".", decimal)


def paired_bars(axis: plt.Axes, names: list[str], reference: list[float], result: list[float], texts: list[tuple[str, str]], labels: tuple[str, str]) -> None:
    """Dua batang mendatar per baris: pembanding abu-abu di atas, hasil proyek ini biru di bawah. texts ditulis di ujung batang."""
    rows = np.arange(len(names))
    for i, (offset, values, color) in enumerate(((-0.19, reference, NEUTRAL), (0.19, result, BLUE))):
        bars = axis.barh(rows + offset, values, height=0.34, color=color, label=labels[i])
        axis.bar_label(bars, labels=[pair[i] for pair in texts], padding=5, color=INK, fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    axis.set_yticks(rows, names)
    axis.set_ylim(len(names) - 0.5, -0.5)
    axis.grid(axis="x")
    axis.spines["left"].set_visible(False)


def legend_above(axis: plt.Axes, title: str) -> None:
    """Judul rata kiri dengan keterangan warna tepat di bawahnya."""
    axis.set_title(title, pad=30)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0.2, handlelength=1, handleheight=1, columnspacing=1.6, labelcolor=INK)
