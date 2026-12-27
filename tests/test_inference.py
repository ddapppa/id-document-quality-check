import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_detector import cut_off_counts
from src import geometry
from src.detector import Detection
from src.evaluation import box_iou, box_map
from src.inference import FOCAL_SHARE, OnnxDetector, OnnxQuality, find_in_any_direction, rectified_size, to_square
from src.quality import LABELS


class FakeSession:
    """Pengganti model ONNX: selalu menebak titik yang sama pada gambar persegi yang diterimanya."""

    def __init__(self, corners, confidence):
        self.guesses = np.zeros((1, 17, 5), np.float32)
        self.guesses[0, 4, 3] = confidence
        self.guesses[0, 5:, 3] = np.column_stack([corners, np.ones(4)]).ravel()

    def run(self, _, inputs):
        assert next(iter(inputs.values())).shape == (1, 3, 640, 640)
        return [self.guesses]


def make_detector(corners, confidence=0.9):
    detector = OnnxDetector.__new__(OnnxDetector)
    detector.session, detector.input_name, detector.image_size = FakeSession(corners, confidence), "images", 640
    return detector


@pytest.mark.parametrize("height, width", [(1280, 960), (960, 1280), (1280, 720), (300, 200)])
def test_corners_return_to_photo_coordinates(height, width):
    truth = np.array([[0.2, 0.3], [0.8, 0.31], [0.79, 0.7], [0.19, 0.68]]) * [width, height]
    pad = round(0.10 * max(height, width))
    _, scale, left, top = to_square(np.zeros((height + 2 * pad, width + 2 * pad, 3), np.uint8), 640)
    found = make_detector((truth + pad) * scale + [left, top]).find(np.zeros((height, width, 3), np.uint8))
    assert np.allclose(found.quad, truth, atol=0.01)


def test_low_confidence_means_no_document():
    corners = np.array([[100, 100], [500, 100], [500, 400], [100, 400]])
    assert make_detector(corners, confidence=0.2).find(np.zeros((640, 480, 3), np.uint8), minimum_confidence=0.5) is None


class UprightOnly:
    """Seperti YOLO yang dilatih dengan dokumen tegak. Keempat sudut dokumennya adalah piksel bernilai 1 sampai 4."""

    def __init__(self, sideways=0.1, upside_down=0.6):
        self.sideways, self.upside_down, self.calls = sideways, upside_down, 0

    def find(self, image, minimum_confidence):
        self.calls += 1
        quad = np.array([np.argwhere(image[..., 0] == value)[0][::-1] for value in (1, 2, 3, 4)], float)
        right, down = quad[1] - quad[0]
        confidence = self.sideways if abs(down) > abs(right) else 0.97 if right > 0 else self.upside_down
        return Detection(quad, confidence) if confidence >= minimum_confidence else None


@pytest.mark.parametrize("turns, calls", [(0, 1), (1, 4), (2, 4), (3, 4)])
def test_turned_photo_is_tried_in_every_direction(turns, calls):
    photo = np.zeros((90, 60, 3), np.uint8)
    for value, (x, y) in enumerate([(10, 20), (50, 25), (48, 60), (12, 55)], start=1):
        photo[y, x] = value
    photo, detector = np.ascontiguousarray(np.rot90(photo, turns)), UprightOnly()
    found = find_in_any_direction(photo, detector, 0.5)
    truth = [np.argwhere(photo[..., 0] == value)[0][::-1] for value in (1, 2, 3, 4)]
    assert np.array_equal(found.quad, truth) and found.confidence == 0.97 and detector.calls == calls


def test_photo_without_document_stays_empty_in_every_direction():
    class Nothing:
        def find(self, image, minimum_confidence):
            return None

    assert find_in_any_direction(np.zeros((90, 60, 3), np.uint8), Nothing(), 0.5) is None


def test_quality_scores_follow_the_label_order():
    class FakeQuality:
        def run(self, _, inputs):
            assert next(iter(inputs.values())).shape == (1, 3, 320, 512)
            return [np.float32([[0, 2, -2, 4]])]

    model = OnnxQuality.__new__(OnnxQuality)
    model.session, model.input_name, model.size = FakeQuality(), "document", (512, 320)
    scores = model.score(np.zeros((504, 800, 3), np.uint8))
    assert list(scores) == LABELS and np.allclose(list(scores.values()), [0.5, 0.881, 0.119, 0.982], atol=0.001)


@pytest.mark.parametrize("tilt", [0, 25, 45])
@pytest.mark.parametrize("width, height, expected", [(85.60, 53.98, (800, 504)), (125, 88, (800, 563))])
def test_card_and_passport_keep_their_shape_when_tilted(width, height, expected, tilt):
    """Dokumen berukuran asli (mm) direbahkan ke belakang, lalu difoto dari jarak 30 cm pada foto 3024 x 4032."""
    x, y = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T * [[width / 2], [height / 2]]
    distance = 300 + y * np.sin(np.radians(tilt))
    quad = np.column_stack([x, y * np.cos(np.radians(tilt))]) / distance[:, None] * FOCAL_SHARE * 4032 + [1512, 2016]
    assert rectified_size(quad, 3024, 4032) == expected


def test_cut_off_is_judged_from_the_guessed_corners():
    table = pd.DataFrame({"source": "clip", "split": "val", "cut_off": [True, True, False, False, True], "lost_guess": [5.0, 1.0, 3.0, 0.0, np.nan]})
    assert cut_off_counts(table).iloc[0].to_dict() == {"images": 5, "cut_off": 3, "found": 1, "missed": 2, "false_alarms": 1}


def test_box_overlap_uses_upright_boxes():
    square, moved = np.array([[0, 0], [10, 0], [10, 10], [0, 10]]), np.array([[5, 0], [15, 0], [15, 10], [5, 10]])
    diamond = np.array([[5, 0], [10, 5], [5, 10], [0, 5]])  # kotak pembungkusnya sama dengan square
    assert box_iou(square, moved) == pytest.approx(1 / 3) and box_iou(diamond, square) == pytest.approx(1)


def test_box_map_follows_the_coco_rule():
    perfect = pd.DataFrame({"found": True, "confidence": [0.9, 0.8, 0.7, 0.6], "box_iou": 1.0})
    assert box_map(perfect) == pytest.approx(1)
    assert box_map(perfect.assign(box_iou=0.72)) == pytest.approx(0.5)  # lolos di 5 dari 10 batas: 0,50 sampai 0,70
    # Setengah dokumen tidak ditemukan: recall berhenti di 0,5, yaitu 51 dari 101 titik.
    assert box_map(perfect.assign(found=[True, True, False, False])) == pytest.approx(51 / 101)
    # Tebakan salah yang paling yakin menurunkan precision menjadi 1/2, 2/3, 3/4 untuk tiga tebakan benar berikutnya.
    assert box_map(perfect.assign(box_iou=[0.0, 1, 1, 1])) == pytest.approx(0.75 * 76 / 101)


def test_background_box_never_touches_the_document():
    rng = np.random.default_rng(0)
    for _ in range(300):
        center, half = rng.uniform([900, 1200], [2100, 2800]), rng.uniform([300, 200], [1100, 700])
        quad = center + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half + rng.uniform(-60, 60, (4, 2))
        x0, y0, x1, y1 = geometry.background_box(rng, quad, 3024, 4032)
        assert 0 <= x0 < x1 <= 3024 and 0 <= y0 < y1 <= 4032
        (left, top), (right, bottom) = quad.min(axis=0), quad.max(axis=0)
        assert x1 <= left or x0 >= right or y1 <= top or y0 >= bottom
