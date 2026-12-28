"""Pengaturan bersama: lokasi folder, nama kelas, dan warna.

Folder yang dipakai (semua relatif terhadap folder proyek ini):
    models/  hasil latih dari Colab (model .pth, meta.json, metrics.json, ...)
    data/    dataset foto (satu folder per kelas; struktur bersarang seperti train/ dan test/ juga terbaca)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("AYAM_MODELS_DIR", PROJECT_ROOT / "models"))
DEFAULT_DATA_DIR = Path(os.environ.get("AYAM_DATA_DIR", PROJECT_ROOT / "data"))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_DIR_NAMES = {"train", "training", "test", "testing", "val", "valid", "validation", "dev"}

ARCH_LABEL = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0"}
MODEL_COLOR = {"mobilenetv2": "#0EA5A4", "efficientnetb0": "#4F46E5"}

# nama tampilan kelas (kunci = nama kanonik dari canon())
DISPLAY = {
    "coccidiosis": "Coccidiosis",
    "healthy": "Sehat",
    "ncd": "Newcastle (NCD)",
    "salmonella": "Salmonella",
}
CLASS_COLOR = {
    "coccidiosis": "#EF4444",
    "healthy": "#10B981",
    "ncd": "#F59E0B",
    "salmonella": "#8B5CF6",
}
FALLBACK_COLORS = ["#4F46E5", "#0EA5A4", "#EC4899", "#64748B", "#F97316", "#14B8A6"]


def canon(name: str) -> str:
    """Samakan penulisan nama kelas: 'cocci', 'Coccidiosis', 'salmo', 'NCD', 'new castle' dst."""
    s = re.sub(r"[^a-z0-9]", "", str(name).lower())
    if "cocci" in s:
        return "coccidiosis"
    if "health" in s or "normal" in s or "sehat" in s:
        return "healthy"
    if "ncd" in s or "newcastle" in s:
        return "ncd"
    if "salmo" in s:
        return "salmonella"
    return s or str(name)


def display_name(name: str) -> str:
    c = canon(name)
    return DISPLAY.get(c, str(name))


def class_color(name: str, idx: int = 0) -> str:
    return CLASS_COLOR.get(canon(name), FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])
