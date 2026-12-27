"""Training mainan di CPU dengan 12 gambar kecil acak. Butuh PyTorch, jadi dilewati di GitHub Actions."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)  # ringan untuk CPU, dan hasilnya selalu sama

from src.guard import SafeStop  # noqa: E402
from src.modeling import train_quality  # noqa: E402
from src.quality import LABELS  # noqa: E402


class StopAt:
    """Pengganti Guard yang menghentikan training pada langkah tertentu."""

    def __init__(self, step=None):
        self.step, self.done = step, 0

    def check(self):
        self.done += 1
        if self.done == self.step:
            raise SafeStop("uji")


@pytest.fixture
def make_args(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    images = {f"{i}.jpg": rng.integers(0, 256, (40, 64, 3), np.uint8) for i in range(12)}
    labels = {label: [(i + k) % 2 for i in range(12)] for k, label in enumerate(LABELS)}
    table = pd.DataFrame({"source": "made", "split": ["train"] * 8 + ["val"] * 4, "file": list(images), **labels})
    real_model = train_quality.build_model
    monkeypatch.setattr(train_quality, "RUN_DIR", tmp_path)
    monkeypatch.setattr(train_quality, "read_image", images.__getitem__)
    monkeypatch.setattr(train_quality, "load_labels", lambda splits: table)
    monkeypatch.setattr(train_quality, "build_model", lambda pretrained: real_model(pretrained=False))
    return lambda name, resume=False: SimpleNamespace(name=name, resume=resume, device="cpu", epochs=3, batch=4, workers=0, width=64, height=40)


def test_resumed_training_gives_exactly_the_same_model(make_args, tmp_path):
    train_quality.train(make_args("whole"), StopAt())
    with pytest.raises(SafeStop):
        train_quality.train(make_args("stopped"), StopAt(5))  # di tengah epoch kedua: 2 langkah training dan 1 validasi per epoch
    assert len(torch.load(tmp_path / "stopped" / "last.pt", weights_only=True)["history"]) == 1
    train_quality.train(make_args("stopped", resume=True), StopAt())

    whole, resumed = (torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("whole", "stopped"))
    assert [(row["loss"], row["val_f1"]) for row in whole["history"]] == [(row["loss"], row["val_f1"]) for row in resumed["history"]]
    assert all(torch.equal(value, resumed["model"][name]) for name, value in whole["model"].items())


def test_only_training_data_uses_extra_processes(monkeypatch):
    pytest.importorskip("ultralytics")
    from src.modeling import train_detector

    seen = {}
    monkeypatch.setattr(train_detector.PoseTrainer, "get_dataloader", lambda self, path, batch_size, rank, mode: seen.update({mode: self.args.workers}))
    trainer = train_detector.DocumentPoseTrainer.__new__(train_detector.DocumentPoseTrainer)
    trainer.args = SimpleNamespace(workers=2)
    for mode in ("train", "val"):
        trainer.get_dataloader("", mode=mode)
    assert seen == {"train": 2, "val": 0} and trainer.args.workers == 2


def test_intact_copy_follows_the_last_checkpoint(tmp_path):
    pytest.importorskip("ultralytics")
    from src.modeling.train_detector import keep_intact_copy

    trainer = SimpleNamespace(wdir=tmp_path, last=tmp_path / "last.pt", best=tmp_path / "best.pt")
    trainer.best.write_bytes(b"terbaik")
    for content in (b"epoch 1", b"epoch 2"):
        trainer.last.write_bytes(content)
        keep_intact_copy(trainer)
    assert (tmp_path / "resume.pt").read_bytes() == b"epoch 2" and trainer.best.read_bytes() == b"terbaik"
