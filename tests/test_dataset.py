import itertools

import numpy as np
import pytest
from PIL import Image

from src import config, dataset, geometry


def test_split_never_depends_on_source_and_covers_every_condition():
    seen = [t for t in config.DOCUMENT_TYPES if t not in dataset.held_out_types()]
    for source, split in itertools.product(("photo", "clip"), ("train", "val", "test")):
        numbers = [n for n in range(100) if dataset.split_of(seen[0], n) == split]
        assert len(numbers) == {"train": 60, "val": 20, "test": 20}[split]
        groups = {dataset.condition_of(n, source) for n in numbers}
        assert groups == {dataset.condition_of(n, source) for n in range(100)}


def test_held_out_types_are_one_card_and_one_passport():
    card, passport = dataset.held_out_types()
    assert card in config.ID_CARD_TYPES and passport in config.PASSPORT_TYPES
    assert {dataset.split_of(t, n) for t in (card, passport) for n in range(100)} == {"test_unseen"}


def test_load_image_applies_exif_rotation(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20)).save(tmp_path / "sideways.jpg", exif=exif)
    assert dataset.load_image(tmp_path / "sideways.jpg").shape == (40, 20, 3)


def test_quad_iou_known_values():
    square = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert geometry.quad_iou(square, square) == pytest.approx(1.0)
    assert geometry.quad_iou(square, square + [5, 0]) == pytest.approx(50 / 150)
    assert geometry.quad_iou(square, square + [20, 0]) == 0.0


def test_corner_error_ignores_starting_corner():
    quad = np.float32([[0, 0], [30, 5], [28, 25], [2, 20]])
    assert geometry.corner_error(np.roll(quad, 2, axis=0), quad) == pytest.approx(0.0)
    assert geometry.corner_error(quad + [3, 0], quad) > 0


def test_rectify_puts_top_left_corner_first():
    image = np.zeros((100, 100, 3), np.uint8)
    image[20:30, 20:30] = 255
    flat = geometry.rectify(image, np.float32([[20, 20], [79, 20], [79, 59], [20, 59]]), 60, 40)
    assert flat[2, 2, 0] == 255 and flat[-3, -3, 0] == 0


def test_lost_percent_measures_area_outside_the_photo():
    quad = np.float32([[-10, 0], [10, 0], [10, 20], [-10, 20]])
    assert geometry.lost_percent(quad, 100, 100) == pytest.approx(50.0)
    assert geometry.lost_percent(quad + [50, 10], 100, 100) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("width, height", [(450, 300), (225, 150)])
def test_rectify_shrinks_without_jagged_edges(width, height):
    # Garis hitam putih selebar satu piksel harus menjadi abu-abu rata saat dikecilkan 2 atau 4 kali, bukan pola garis palsu.
    # Pengecilan 3 kali tidak dipakai, karena rata-rata tiga piksel dari garis selang-seling memang tidak pernah rata.
    stripes = np.zeros((600, 900, 3), np.uint8)
    stripes[:, ::2] = 255
    flat = geometry.rectify(stripes, np.float32([[0, 0], [899, 0], [899, 599], [0, 599]]), width, height)
    assert flat.shape == (height, width, 3)
    assert abs(float(flat.mean()) - 127.5) < 3 and float(flat.std()) < 5
