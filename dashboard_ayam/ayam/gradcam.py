"""Grad-CAM: peta panas bagian foto yang paling memengaruhi keputusan model.

Cara kerja singkat: ambil keluaran lapisan konvolusi terakhir (A), hitung seberapa besar tiap kanal
memengaruhi skor kelas (rata-rata gradien), jumlahkan kanal berbobot itu, buang nilai negatif (ReLU),
lalu perbesar ke ukuran foto. Merah = pengaruh besar, biru = pengaruh kecil.
"""
from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gradcam(model, layer, x: torch.Tensor, class_idx: int | None = None):
    """x: tensor (1,3,H,W) yang sudah dinormalisasi. Mengembalikan (cam HxW 0..1, kelas yang dijelaskan, probabilitas)."""
    model.eval()
    store: dict = {}

    def fwd_hook(_m, _inp, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            xin = x.detach().clone().requires_grad_(True)
            logits = model(xin)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            idx = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
            model.zero_grad(set_to_none=True)
            logits[0, idx].backward()
    finally:
        handle.remove()
    a = store["a"][0].detach()
    g = store["g"][0]
    w = g.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((w * a).sum(dim=0))
    cam = cam / cam.max().clamp_min(1e-30)   # normalisasi relatif (nilai mentah bisa sangat kecil)
    cam = F.interpolate(cam[None, None], size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy(), idx, probs


def overlay(img_rgb: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Tempel peta panas (colormap 'jet') di atas foto."""
    base = np.asarray(img_rgb.convert("RGB").resize((cam.shape[1], cam.shape[0])), dtype=np.float32) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3].astype(np.float32)
    mix = (1 - alpha) * base + alpha * heat
    return Image.fromarray((np.clip(mix, 0, 1) * 255).astype(np.uint8))
