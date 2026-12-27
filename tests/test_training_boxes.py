"""Kotak dokumen setelah gambar training diacak. Butuh Ultralytics, jadi dilewati di GitHub Actions."""
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from scripts.make_yolo_dataset import label_line  # noqa: E402
from src.modeling import train_detector  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402

SIZE = 320


@pytest.fixture
def trainer(tmp_path):
    """Trainer tanpa model. Datanya 6 gambar acak, masing-masing dengan satu dokumen miring."""
    rng = np.random.default_rng(0)
    for kind in ("images", "labels"):
        (tmp_path / kind / "train").mkdir(parents=True)
    for i in range(6):
        quad = np.array([[90, 120], [230, 90], [240, 190], [100, 220]]) + rng.uniform(-15, 15, (4, 2))
        cv2.imwrite(str(tmp_path / "images" / "train" / f"{i}.jpg"), rng.integers(0, 256, (SIZE, SIZE, 3), np.uint8))
        (tmp_path / "labels" / "train" / f"{i}.txt").write_text(label_line(quad, SIZE, SIZE, pad=0))
    trainer = train_detector.DocumentPoseTrainer.__new__(train_detector.DocumentPoseTrainer)
    trainer.args = get_cfg(overrides=dict(task="pose", imgsz=SIZE, **train_detector.AUGMENTATION))
    trainer.data = {"names": {0: "document"}, "nc": 1, "channels": 3, "kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]}
    trainer.model = SimpleNamespace(stride=torch.tensor([32]))
    return trainer


def box_to_document(dataset) -> np.ndarray:
    """Luas kotak dibanding dokumennya, untuk semua dokumen yang utuh di dalam gambar. Kotak yang pas bernilai 1."""
    random.seed(0)
    np.random.seed(0)
    ratios = []
    for i in range(20 * len(dataset)):
        item = dataset[i % len(dataset)]
        for box, corners in zip(item["bboxes"].numpy(), item["keypoints"].numpy()):
            if (corners[:, 2] > 0).all():
                ratios.append(box[2] * box[3] / np.ptp(corners[:, :2], axis=0).prod())
    return np.array(ratios)


def test_training_boxes_fit_the_rotated_document(trainer, tmp_path):
    folder = str(tmp_path / "images" / "train")
    fitted = box_to_document(trainer.build_dataset(folder, batch=2))
    assert len(fitted) > 50 and np.allclose(fitted, 1, atol=0.01)
    # Bawaan Ultralytics memang melebar. Kalau baris ini gagal, penyesuaian build_dataset sudah tidak diperlukan.
    assert box_to_document(train_detector.PoseTrainer.build_dataset(trainer, folder, batch=2)).mean() > 1.05


def test_validation_labels_stay_as_they_are(trainer, tmp_path):
    dataset = trainer.build_dataset(str(tmp_path / "images" / "train"), mode="val", batch=2)
    assert all(len(label["segments"]) == 0 for label in dataset.labels)
