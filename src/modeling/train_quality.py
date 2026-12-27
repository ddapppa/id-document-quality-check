"""Latih MobileNetV3-Small untuk mengenali buram, silau, gelap, dan terlalu terang sekaligus.

Jalankan dari folder proyek. Mulai dari uji singkat, baru dinaikkan bertahap:
    python -m src.modeling.train_quality --device cuda --name uji --minutes 12
    python -m src.modeling.train_quality --device cuda --batch 32 --workers 2
Kalau terhenti, jalankan lagi dengan tambahan --resume untuk melanjutkan dari epoch terakhir yang selesai.
RAM, VRAM, suhu, dan daya GPU dicatat di runs/logs. Batas berhentinya ada di src/config.py.
Data uji tidak disentuh di sini. Batas nilai setiap masalah dipilih pada data val, buatan dan asli.
"""
import argparse
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src import config
from src.evaluation import read_image
from src.guard import Guard, SafeStop, require_checkpoint, write_safely
from src.quality import LABELS
from src.quality_evaluation import choose_thresholds, load_labels, measure_labels
from src.quality_model import INPUT_SIZE, build_model, to_input

RUN_DIR = config.MODELS_DIR / "quality"


class QualityImages(Dataset):
    def __init__(self, table, size: tuple[int, int], augment: bool) -> None:
        self.files, self.size, self.augment = table["file"].tolist(), size, augment
        self.labels = table[LABELS].fillna(0).to_numpy(np.float32, copy=True)  # salinan, karena PyTorch butuh array yang bisa ditulis

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        cv2.setNumThreads(1)
        image = read_image(self.files[index])
        if self.augment:  # kecerahan tidak diubah, karena itu bagian dari labelnya
            if torch.rand(()) < 0.5:
                image = image[:, ::-1]
            if torch.rand(()) < 0.5:
                image = image[::-1, ::-1]
            # Sudut dari detektor tidak selalu tepat, jadi tepi dokumen dipotong sedikit secara acak.
            height, width = image.shape[:2]
            left, right, top, bottom = (torch.rand(4).numpy() * 0.03 * [width, width, height, height]).astype(int)
            image = image[top:height - bottom, left:width - right]
            tint = 1 + 0.16 * (torch.rand(3).numpy() - 0.5)
            image = np.clip(image * (tint / tint.mean()), 0, 255).astype(np.uint8)
        return torch.from_numpy(to_input(np.ascontiguousarray(image), self.size)), torch.from_numpy(self.labels[index])


def fixed_loader(table, size: tuple[int, int]) -> DataLoader:
    """Tanpa proses tambahan, supaya tidak bertumpuk dengan pembaca data training."""
    return DataLoader(QualityImages(table, size, augment=False), batch_size=64)


@torch.inference_mode()
def predict(model, loader: DataLoader, device: str, guard: Guard) -> np.ndarray:
    model.eval()
    scores = []
    for images, _ in loader:
        scores.append(torch.sigmoid(model(images.to(device)).float()).cpu().numpy())
        guard.check()
    return np.concatenate(scores)


def with_scores(table, scores: np.ndarray):
    return table.assign(**{f"score_{label}": scores[:, i].astype(float) for i, label in enumerate(LABELS)})


def save(path: Path, content: dict) -> None:
    buffer = io.BytesIO()
    torch.save(content, buffer)
    write_safely(path, buffer.getvalue())


def train(args, guard: Guard) -> None:
    folder, use_gpu = RUN_DIR / args.name, args.device != "cpu"
    folder.mkdir(parents=True, exist_ok=True)
    saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True) if args.resume else None
    # Laju belajar mengikuti jumlah epoch dan batch, jadi training yang dilanjutkan memakai rencana yang sama.
    plan = saved["plan"] if saved else {"epochs": args.epochs, "batch": args.batch, "size": (args.width, args.height)}
    size = tuple(plan["size"])

    torch.manual_seed(config.SEED)
    table = load_labels(["train", "val"])
    training = table[(table["source"] == "made") & (table["split"] == "train")]
    val = table[(table["source"] == "made") & (table["split"] == "val")].reset_index(drop=True)
    loader = DataLoader(QualityImages(training, size, augment=True), batch_size=plan["batch"], shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    val_loader = fixed_loader(val, size)
    model = build_model(pretrained=not args.resume).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=plan["epochs"] * len(loader))
    scaler, loss_of = torch.amp.GradScaler(enabled=use_gpu), torch.nn.BCEWithLogitsLoss()
    best, history = -1.0, []
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        if saved["scaler"]:  # kosong kalau epoch sebelumnya dilatih di CPU
            scaler.load_state_dict(saved["scaler"])
        best, history = saved["best"], saved["history"]
        print(f"Melanjutkan setelah epoch {len(history)} dari {plan['epochs']}, batch {plan['batch']}")
        torch.set_rng_state(saved["random_state"])

    for epoch in range(len(history) + 1, plan["epochs"] + 1):
        model.train()
        start, losses = time.perf_counter(), []
        for images, labels in loader:
            with torch.autocast("cuda" if use_gpu else "cpu", enabled=use_gpu):
                loss = loss_of(model(images.to(args.device)), labels.to(args.device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
            guard.check()
        scored = with_scores(val, predict(model, val_loader, args.device, guard))
        f1 = float(measure_labels(scored, dict.fromkeys(LABELS, 0.5))["f1"].mean())
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "val_f1": round(f1, 4), "seconds": round(time.perf_counter() - start, 1)})
        print(history[-1], flush=True)
        if f1 > best:
            best = f1
            save(folder / "best.pt", {"model": model.state_dict(), "size": size, "epoch": epoch})
        save(folder / "last.pt", {"plan": plan, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                                  "scaler": scaler.state_dict(), "random_state": torch.get_rng_state(), "best": best, "history": history})

    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True)["model"])
    everything = table[table["split"] == "val"].reset_index(drop=True)
    scored = with_scores(everything, predict(model, fixed_loader(everything, size), args.device, guard))
    thresholds = choose_thresholds(scored)
    write_safely(folder / "summary.json", json.dumps({"size": size, "thresholds": thresholds, "history": history}, indent=2).encode("utf-8"))
    print("batas:", {label: round(value, 4) for label, value in thresholds.items()})
    print(measure_labels(scored, thresholds).round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0, choices=range(config.MAX_WORKERS + 1), help="proses tambahan untuk membaca data training")
    parser.add_argument("--minutes", type=float, help="berhenti dengan aman setelah sekian menit, untuk uji singkat")
    parser.add_argument("--width", type=int, default=INPUT_SIZE[0])
    parser.add_argument("--height", type=int, default=INPUT_SIZE[1])
    parser.add_argument("--name", default="mobilenet_v3_small")
    parser.add_argument("--resume", action="store_true", help="lanjutkan dari checkpoint; epoch, batch, dan ukuran mengikuti checkpoint")
    args = parser.parse_args()

    checkpoint = RUN_DIR / args.name / "last.pt"
    require_checkpoint(checkpoint, args.resume)
    try:
        with Guard("train_quality", cores=4, minutes=args.minutes, need_gpu=args.device != "cpu") as guard:
            train(args, guard)
    except SafeStop as stop:
        print(stop)
        print("Lanjutkan dengan --resume." if checkpoint.exists() else "Belum ada epoch yang selesai, jadi belum ada checkpoint.")


if __name__ == "__main__":
    main()
