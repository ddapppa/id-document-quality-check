"""Model kualitas foto: MobileNetV3-Small dengan empat keluaran, satu untuk setiap masalah."""
import cv2
import numpy as np

from src import config
from src.quality import LABELS

# Lebar dan tinggi. Ukuran umum 224 x 224 berisiko: buram 2 piksel pada dokumen selebar 800 piksel tinggal
# setengah piksel di sana, jadi hampir tidak terlihat lagi.
INPUT_SIZE = (512, 320)
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])  # nilai standar ImageNet


def to_input(document: np.ndarray, size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Dokumen RGB yang sudah diluruskan menjadi masukan model (3, tinggi, lebar)."""
    small = cv2.resize(document, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((small - MEAN) / STD).transpose(2, 0, 1)


def build_model(pretrained: bool = True):
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.hub.set_dir(config.MODELS_DIR / "pretrained")
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(LABELS))
    return model
