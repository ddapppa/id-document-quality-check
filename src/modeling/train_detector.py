"""Latih YOLO pose untuk menemukan dokumen beserta keempat sudutnya.

Jalankan dari folder proyek. Mulai dari uji singkat, baru dinaikkan bertahap:
    python -m src.modeling.train_detector --device 0 --name uji --minutes 12
    python -m src.modeling.train_detector --device 0 --batch 16 --workers 2
Kalau terhenti, jalankan lagi dengan tambahan --resume untuk melanjutkan dari epoch terakhir yang selesai.
RAM, VRAM, suhu, dan daya GPU dicatat di runs/logs. Batas berhentinya ada di src/config.py.
"""
import argparse
import os

from src import config
from src.guard import Guard, SafeStop, require_checkpoint, write_safely

# Harus diatur sebelum import: setelan Ultralytics disimpan di dalam proyek, dan ia tidak boleh memasang paket sendiri.
os.environ.setdefault("YOLO_CONFIG_DIR", str(config.ROOT / "runs"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO, settings  # noqa: E402
from ultralytics.models.yolo.pose import PoseTrainer  # noqa: E402
import yaml  # noqa: E402

RUN_DIR = config.MODELS_DIR / "detector"

# Toleransi jarak sudut saat training. Bawaan Ultralytics untuk 4 titik adalah 0,25, terlalu longgar: pada dokumen
# selebar 200 piksel, sudut yang meleset 20 piksel masih dinilai 94% benar. Dengan 0,05 nilainya tinggal 23%,
# setara dengan titik tubuh manusia pada data COCO (0,025 sampai 0,107).
CORNER_SIGMA = 0.05

AUGMENTATION = {
    "fliplr": 0.0,        # dokumen yang dicerminkan tidak pernah ada, tulisannya jadi terbalik
    "degrees": 20.0,      # dokumen sering dipegang agak miring
    "perspective": 0.0005,
    "scale": 0.5,         # dokumen bisa jauh (3% luas foto) atau dekat (35%)
    "hsv_v": 0.5,         # terang dan redup
}


class DocumentPoseTrainer(PoseTrainer):
    """PoseTrainer bawaan Ultralytics dengan dua penyesuaian."""

    def build_dataset(self, img_path, mode="train", batch=None):
        """Rapatkan kotak training ke dokumennya.

        Saat gambar diputar, Ultralytics ikut memutar kotaknya lalu membungkusnya dengan kotak baru, sehingga kotak itu
        rata-rata 15% lebih besar dari dokumennya. Kalau garis tepi bendanya tersedia, kotak dihitung ulang dari garis
        itu. Untuk dokumen, garis tepinya adalah keempat sudut.
        """
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            for label in dataset.labels:
                label["segments"] = [corners[:, :2] for corners in label["keypoints"]]
        return dataset

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Hanya data training yang memakai proses tambahan. Bawaannya menambah dua kali lipat lagi untuk validasi."""
        workers = self.args.workers
        if mode == "val":
            self.args.workers = 0
        try:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        finally:
            self.args.workers = workers


def keep_intact_copy(trainer) -> None:
    """Simpan checkpoint yang pasti utuh di resume.pt.

    Ultralytics menimpa last.pt dan best.pt langsung di tempatnya, jadi keduanya bisa rusak kalau komputer macet.
    """
    write_safely(trainer.wdir / "resume.pt", trainer.last.read_bytes())
    secure_best(trainer)


def secure_best(trainer) -> None:
    if trainer.best.exists():
        write_safely(trainer.best, trainer.best.read_bytes())


def new_run(args) -> dict:
    """Setelan training baru."""
    data = yaml.safe_load((config.PROCESSED_DIR / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    data_file = RUN_DIR / f"{args.name}_data.yaml"
    write_safely(data_file, yaml.safe_dump(data | {"kpt_oks_sigmas": [args.corner_sigma] * 4}).encode("utf-8"))
    return dict(data=str(data_file), epochs=args.epochs, imgsz=args.image_size, batch=args.batch or 4, fraction=args.fraction,
                patience=15, seed=config.SEED, plots=True, project=str(RUN_DIR), name=args.name, exist_ok=True, **AUGMENTATION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu, atau 0 untuk GPU pertama")
    parser.add_argument("--weights", default=str(config.MODELS_DIR / "pretrained" / "yolo26n-pose.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, help="bawaannya 4, atau sama dengan checkpoint saat --resume")
    parser.add_argument("--workers", type=int, default=0, choices=range(config.MAX_WORKERS + 1), help="proses tambahan untuk membaca data training")
    parser.add_argument("--minutes", type=float, help="berhenti dengan aman setelah sekian menit, untuk uji singkat")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=1.0, help="porsi data training, untuk mengukur waktu")
    parser.add_argument("--corner-sigma", type=float, default=CORNER_SIGMA)
    parser.add_argument("--name", default="yolo26n_pose")
    parser.add_argument("--resume", action="store_true", help="lanjutkan dari checkpoint; setelan lain mengikuti checkpoint")
    args = parser.parse_args()

    checkpoint = RUN_DIR / args.name / "weights" / "resume.pt"
    require_checkpoint(checkpoint, args.resume)
    settings.update({"sync": False})  # jangan kirim statistik pemakaian
    # Ditulis sebagai alamat file, bukan resume=True. Dengan True, checkpoint yang tidak lengkap membuat Ultralytics
    # memulai training baru dari awal tanpa berhenti.
    options = {"resume": str(checkpoint)} | ({"batch": args.batch} if args.batch else {}) if args.resume else new_run(args)
    try:
        with Guard("train_detector", cores=4, minutes=args.minutes, need_gpu=args.device != "cpu") as guard:
            model = YOLO(checkpoint if args.resume else args.weights)
            for event in ("on_train_batch_end", "on_val_batch_end"):
                model.add_callback(event, lambda _: guard.check())
            model.add_callback("on_model_save", keep_intact_copy)
            model.add_callback("on_train_end", secure_best)
            model.train(trainer=DocumentPoseTrainer, device=args.device, workers=args.workers, **options)
    except SafeStop as stop:
        print(stop)
        print("Lanjutkan dengan --resume." if checkpoint.exists() else "Belum ada epoch yang selesai, jadi belum ada checkpoint.")


if __name__ == "__main__":
    main()
