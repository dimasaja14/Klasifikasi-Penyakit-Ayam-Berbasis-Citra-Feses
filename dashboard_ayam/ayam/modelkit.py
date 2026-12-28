"""Membangun, memuat, dan memakai model (PyTorch + torchvision).

Dua arsitektur yang dibandingkan:
    mobilenetv2     -> torchvision.models.mobilenet_v2
    efficientnetb0  -> torchvision.models.efficientnet_b0
Hanya kepala klasifikasi (lapisan terakhir) yang diganti sesuai jumlah kelas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if arch == "mobilenetv2":
        w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v2(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "efficientnetb0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"arsitektur tidak dikenal: {arch}")
    return m


def gradcam_layer(model: nn.Module) -> nn.Module:
    """Lapisan konvolusi terakhir (keluaran 1280 x 7 x 7 untuk input 224) pada kedua arsitektur."""
    return model.features[-1]


def load_model(arch: str, num_classes: int, path, device: str = "cpu") -> nn.Module:
    m = build_model(arch, num_classes, pretrained=False)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    m.load_state_dict(state)
    return m.to(device).eval()


def load_image(src) -> Image.Image:
    """Buka foto (path atau file-like), putar sesuai EXIF, jadikan RGB."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def resize_for_model(img: Image.Image, img_size: int) -> Image.Image:
    return img.resize((img_size, img_size), Image.BILINEAR)


def to_tensor(img_resized: Image.Image, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    a = torch.from_numpy(np.asarray(img_resized, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (a - m) / s


@torch.no_grad()
def predict_proba(model: nn.Module, batch: torch.Tensor, device: str = "cpu", bs: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(batch), bs):
        logits = model(batch[i:i + bs].to(device))
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def model_size_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
