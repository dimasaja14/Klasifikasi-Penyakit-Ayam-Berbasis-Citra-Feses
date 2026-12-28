"""Bagian bersama dashboard: memuat hasil latih (model, meta, metrik), membaca dataset, prediksi, Grad-CAM, tampilan.

Hasil latih dibuat oleh notebooks/Latih_Colab_Ayam.ipynb dan disimpan di folder models/ (lihat README.md).
Dashboard TIDAK pernah menampilkan prediksi palsu: kalau model belum ada, muncul petunjuk cara mengisinya.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageOps

from . import config
from .config import ARCH_LABEL, MODEL_COLOR, canon, class_color, display_name
from .data import scan_dataset
from .gradcam import gradcam, overlay
from .modelkit import gradcam_layer, load_image, load_model, predict_proba, resize_for_model, to_tensor

try:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
except Exception:  # noqa: BLE001
    pass

PALETTE = ["#4F46E5", "#0EA5A4", "#F59E0B", "#EC4899", "#10B981", "#8B5CF6", "#EF4444", "#64748B"]
SPLIT_LABEL = {"train": "Latih", "val": "Validasi", "test": "Uji", "": "Tidak dikenal"}
IMG_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]


# =========================================================================== hasil latih
def _stamp(models_dir: Path) -> float:
    try:
        return max((p.stat().st_mtime for p in models_dir.glob("*") if p.is_file()), default=0.0)
    except OSError:
        return 0.0


def _required_files(models_dir: Path) -> list[str]:
    meta_p = models_dir / "meta.json"
    need = ["meta.json", "metrics.json"]
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            need += [m["file"] for m in meta.get("models", {}).values()]
        except Exception:  # noqa: BLE001
            need += ["mobilenetv2.pth", "efficientnetb0.pth"]
    else:
        need += ["mobilenetv2.pth", "efficientnetb0.pth"]
    return need


def missing_files() -> list[str]:
    return [f for f in _required_files(config.MODELS_DIR) if not (config.MODELS_DIR / f).exists()]


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_resource(show_spinner="Memuat model...")
def _load_bundle(models_dir: str, stamp: float) -> dict:
    d = Path(models_dir)
    meta = _read_json(d / "meta.json")
    classes = meta["class_names"]
    models = {a: load_model(a, len(classes), d / info["file"]) for a, info in meta["models"].items()}
    split = _read_json(d / "split.json")
    key2split = {k: s for s, keys in split.items() for k in keys}
    # cadangan bila folder dataset kamu berbeda tingkat dari saat Colab: cocokkan lewat "kelas/namafile"
    tail: dict[tuple[str, str], list[str]] = {}
    for k, s in key2split.items():
        parts = k.split("/")
        tail.setdefault((canon(parts[-2]) if len(parts) > 1 else "", parts[-1]), []).append(s)
    tail2split = {t: v[0] for t, v in tail.items() if len(v) == 1}
    tp = pd.read_csv(d / "test_predictions.csv") if (d / "test_predictions.csv").exists() else pd.DataFrame()
    return {
        "meta": meta, "metrics": _read_json(d / "metrics.json"), "history": _read_json(d / "history.json"),
        "models": models, "classes": classes, "canon": [canon(c) for c in classes],
        "img_size": int(meta["img_size"]), "mean": meta["mean"], "std": meta["std"],
        "key2split": key2split, "tail2split": tail2split, "test_pred": tp,
        "stamp": stamp,
    }


def bundle() -> dict | None:
    """Hasil latih yang sudah dimuat, atau None bila belum lengkap."""
    if missing_files():
        return None
    return _load_bundle(str(config.MODELS_DIR), _stamp(config.MODELS_DIR))


def require() -> dict | None:
    """Kembalikan bundle; kalau belum ada, tampilkan petunjuk jelas (tanpa prediksi palsu)."""
    b = bundle()
    if b is not None:
        if b["meta"].get("fast_test"):
            st.error(
                "**Model ini hanya hasil uji alur (FAST_TEST).** Dilatih tanpa bobot ImageNet pada foto tiruan, "
                "jadi angka dan prediksinya tidak bermakna. Latih ulang di Colab dengan `FAST_TEST = False`.",
                icon="🚧",
            )
        return b
    miss = missing_files()
    st.warning(
        "**Hasil latih belum tersedia.**\n\n"
        f"Berkas yang dicari di `{config.MODELS_DIR}`: " + ", ".join(f"`{m}`" for m in miss) + ".\n\n"
        "Cara mengisinya: (1) jalankan `notebooks/Latih_Colab_Ayam.ipynb` di Google Colab (Run all), "
        "(2) unduh `hasil_ayam.zip`, (3) ekstrak ke folder proyek ini sehingga muncul `models/mobilenetv2.pth`, "
        "`models/efficientnetb0.pth`, `models/meta.json`, dst., lalu (4) muat ulang halaman ini.",
        icon="⚠️",
    )
    return None


def archs(b: dict) -> list[str]:
    return list(b["models"].keys())


def cname(b: dict, i: int) -> str:
    return display_name(b["classes"][i])


def cnames(b: dict) -> list[str]:
    return [display_name(c) for c in b["classes"]]


def true_index(b: dict, cls_folder: str) -> int | None:
    """Indeks kelas model untuk nama folder dataset (dicocokkan lewat nama kanonik)."""
    c = canon(cls_folder)
    return b["canon"].index(c) if c in b["canon"] else None


# =========================================================================== dataset
def data_dir() -> Path:
    return Path(st.session_state.get("data_dir") or config.DEFAULT_DATA_DIR)


@st.cache_data(show_spinner="Memindai folder dataset...")
def _scan(root: str, nonce: int) -> pd.DataFrame:
    return scan_dataset(root)


def dataset(b: dict | None = None) -> pd.DataFrame:
    """Tabel semua foto dataset + kolom split (latih/val/uji) bila hasil latih tersedia."""
    root = str(data_dir())
    df = _scan(root, st.session_state.get("scan_nonce", 0)).copy()
    if len(df) == 0:
        return df
    if b is not None:
        def look(r):
            s = b["key2split"].get(r.key)
            if s is None:
                s = b["tail2split"].get((canon(r.cls), r.fname))
            return s or ""
        df["split"] = [look(r) for r in df.itertuples()]
        df["true_idx"] = [true_index(b, c) for c in df["cls"]]
    else:
        df["split"] = ""
        df["true_idx"] = None
    df["class_display"] = [display_name(c) for c in df["cls"]]
    return df


def need_data(df: pd.DataFrame) -> bool:
    """True bila dataset ada. Kalau tidak, tampilkan petunjuk."""
    if len(df):
        return True
    st.warning(
        f"**Foto dataset tidak ditemukan** di `{data_dir()}`.\n\n"
        "Unduh dataset dari Kaggle (`allandclive/chicken-disease-1`), ekstrak ke folder `data/` di proyek ini "
        "(satu folder per kelas, atau dengan `train/` dan `test/` di dalamnya), atau isi lokasi lain di kolom "
        "**Folder dataset** pada sidebar. Lalu klik **Pindai ulang**. Menu Prediksi tetap bisa dipakai lewat unggah foto.",
        icon="📁",
    )
    return False


# =========================================================================== gambar & prediksi
@st.cache_data(show_spinner=False, max_entries=800)
def thumb(path: str, mtime: float, size: int = 320) -> Image.Image:
    im = Image.open(path)
    try:
        im.draft("RGB", (size * 2, size * 2))
    except Exception:  # noqa: BLE001
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    return ImageOps.fit(im, (size, size), method=Image.BILINEAR)   # potong tengah jadi persegi supaya grid rapi


def mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


def _tensor_batch(b: dict, images: list[Image.Image]) -> torch.Tensor:
    return torch.stack([to_tensor(resize_for_model(im, b["img_size"]), b["mean"], b["std"]) for im in images])


def _predict_images(images: list[Image.Image], use: tuple[str, ...]) -> dict[str, np.ndarray]:
    b = bundle()
    x = _tensor_batch(b, images)
    return {a: predict_proba(b["models"][a], x) for a in use}


@st.cache_data(show_spinner=False, max_entries=200)
def _pred_paths(paths: tuple, mtimes: tuple, use: tuple, stamp: float) -> dict[str, np.ndarray]:
    return _predict_images([load_image(p) for p in paths], use)


@st.cache_data(show_spinner=False, max_entries=60)
def _pred_blobs(blobs: tuple, use: tuple, stamp: float) -> dict[str, np.ndarray]:
    return _predict_images([load_image(io.BytesIO(x)) for x in blobs], use)


def predict_many(b: dict, items: list, use: list[str], progress=None, chunk: int = 16) -> dict[str, np.ndarray]:
    """items: daftar path (str) atau bytes. Mengembalikan {arsitektur: array probabilitas (n, kelas)}."""
    out: dict[str, list] = {a: [] for a in use}
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        if isinstance(part[0], (bytes, bytearray)):
            res = _pred_blobs(tuple(bytes(x) for x in part), tuple(use), b["stamp"])
        else:
            res = _pred_paths(tuple(part), tuple(mtime(p) for p in part), tuple(use), b["stamp"])
        for a in use:
            out[a].append(res[a])
        if progress is not None:
            progress.progress(min(1.0, (s + len(part)) / len(items)), text=f"Memprediksi {min(s + len(part), len(items))}/{len(items)} foto")
    return {a: np.concatenate(v) if v else np.zeros((0, len(b["classes"]))) for a, v in out.items()}


def _cam(b: dict, img: Image.Image, arch: str, target: int | None):
    small = resize_for_model(img, b["img_size"])
    x = to_tensor(small, b["mean"], b["std"])[None]
    m = b["models"][arch]
    cam, idx, probs = gradcam(m, gradcam_layer(m), x, class_idx=target)
    return overlay(small, cam), idx, probs


@st.cache_data(show_spinner=False, max_entries=300)
def cam_path(path: str, mt: float, arch: str, target: int, stamp: float):
    """Grad-CAM satu foto dari path. target = -1 berarti kelas yang diprediksi model."""
    return _cam(bundle(), load_image(path), arch, None if target < 0 else target)


@st.cache_data(show_spinner=False, max_entries=100)
def cam_blob(blob: bytes, arch: str, target: int, stamp: float):
    return _cam(bundle(), load_image(io.BytesIO(blob)), arch, None if target < 0 else target)


# =========================================================================== tampilan
CSS = """
<style>
.block-container {padding: 1.8rem 2rem 3.5rem; max-width: 1480px;}
[data-testid="stAppViewContainer"] {background: #F4F1E8;}
[data-testid="stHeader"] {background: rgba(244,241,232,.94);}
[data-testid="stSidebar"] {
  background: #ECE8D9;
  border-right: 1px solid #D9D2BE;
}
[data-testid="stSidebar"] > div:first-child {padding-top: 1.15rem;}
[data-testid="stRadio"] > div {gap: .35rem;}
[data-testid="stRadio"] label {
  border-left: 3px solid transparent;
  border-radius: 5px;
  padding: .42rem .55rem;
  transition: background .16s ease, color .16s ease, border-color .16s ease;
}
[data-testid="stRadio"] label:hover {background: rgba(61,101,72,.09);}
[data-testid="stRadio"] label:has(input:checked) {
  background: #3D6548;
  border-left-color: #D6A342;
}
[data-testid="stRadio"] label:has(input:checked) p,
[data-testid="stRadio"] label:has(input:checked) span {color: #fff !important;}
.sidebar-brand {display:flex; align-items:center; gap:.7rem; margin:0 0 .75rem; padding:.15rem .15rem 1rem;
  border-bottom:1px solid #D3CDBB;}
.sidebar-mark {display:flex; flex:0 0 42px; align-items:center; justify-content:center; width:42px; height:42px;
  border:1px solid #C5A45F; border-radius:50%; background:#3D6548; color:#F8F1DE; font-size:1.25rem;}
.sidebar-brand strong {display:block; color:#294735; font-size:1.02rem; line-height:1.25;}
.sidebar-brand small {display:block; margin-top:3px; color:#7A705A; font-size:.62rem; font-weight:700; letter-spacing:.13em;}
.sidebar-section-label {margin:.1rem 0 .55rem; color:#8A7852; font-size:.66rem; font-weight:750; letter-spacing:.13em;}
[data-testid="stSidebar"] [data-testid="stTextInput"] input {
  border:1px solid #D0C9B8; border-radius:7px; background:#FBF9F2; color:#344238;
  font-size:.78rem;
}
[data-testid="stSidebar"] [data-testid="stTextInput"] input:focus {
  border-color:#3D6548; box-shadow:0 0 0 1px #3D6548;
}
[data-testid="stSidebar"] div.stButton > button {
  border:1px solid #CEC7B5; border-radius:7px; background:#F8F5EB; color:#3D6548;
  font-weight:650;
}
[data-testid="stSidebar"] div.stButton > button:hover {background:#E4E7D7; border-color:#3D6548;}
[data-testid="stSidebar"] hr {border-color:#D3CDBB; margin:.95rem 0 1rem;}
.sidebar-status {display:flex; align-items:center; gap:.5rem; margin-top:.9rem; padding:.6rem .7rem;
  border:1px solid #D5D0C0; border-radius:7px; background:#F8F5EB; color:#465447;
  font-size:.82rem; font-weight:650;}
.sidebar-status span {width:8px; height:8px; border-radius:50%; background:#B85C3C;}
.sidebar-status.ready span {background:#52764C; box-shadow:0 0 0 3px rgba(82,118,76,.13);}
.sidebar-path {margin:.7rem .1rem 0;}
.sidebar-path small {display:block; margin-bottom:.28rem; color:#887B60; font-size:.61rem; font-weight:700; letter-spacing:.12em;}
.sidebar-path code {display:block; overflow-wrap:anywhere; white-space:normal; color:#6C7065; font-size:.65rem; line-height:1.5;}
h1, h2, h3 {letter-spacing: -.025em;}
h2, h3 {color: #303C32;}
.hero {
  background: #294735;
  color: #fff; padding: 1.8rem 2rem; border-left: 5px solid #D6A342;
  border-radius: 3px 12px 12px 3px; margin-bottom: 1.35rem;
  box-shadow: 0 7px 18px rgba(46,53,45,.09);
}
.hero h1 {color: #fff; font-size: clamp(1.7rem,3vw,2.35rem); line-height: 1.15; margin: 0 0 .5rem; padding: 0;}
.hero p {color: rgba(255,255,255,.84); margin: 0; font-size: 1rem; line-height: 1.6; max-width: 70ch;}
div[data-testid="stMetric"] {
  background: #FBF9F2; border: 1px solid #DED9C9; border-left: 3px solid #D6A342;
  padding: .9rem 1rem; border-radius: 10px;
  box-shadow: 0 3px 10px rgba(46,53,45,.035);
}
div[data-testid="stMetricLabel"] {color: #73776B;}
div[data-testid="stMetricValue"] {color: #294735; font-weight: 700;}
div.stButton > button, div.stDownloadButton > button {
  border-radius: 8px; font-weight: 600; min-height: 2.55rem;
  transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  transform: translateY(-1px); box-shadow: 0 5px 12px rgba(46,53,45,.1);
  border-color: #3D6548;
}
div[data-testid="stAlert"] {border-radius: 9px; border: 1px solid rgba(125,115,88,.18);}
div[data-testid="stDataFrame"], div[data-testid="stPlotlyChart"] {
  border-radius: 10px;
}
[data-testid="stFileUploader"] section {
  border-radius: 10px; border-color: #B8B39F; background: #FBF9F2;
}
.result {
  border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: .65rem;
  background: #F8F4E8; border-left: 4px solid #3D6548;
  border-top: 1px solid #DED9C9; border-right: 1px solid #DED9C9; border-bottom: 1px solid #DED9C9;
}
.result .label {font-size: 1.65rem; font-weight: 750; line-height: 1.15; color: #294735;}
.result .sub {opacity: .75; font-size: .9rem;}
.badge {display:inline-block; font-size:.72rem; padding:.05rem .45rem; border-radius:999px; margin-right:.25rem; font-weight:600;}
.badge.ok {background: rgba(16,185,129,.15); color:#047857;}
.badge.bad {background: rgba(239,68,68,.15); color:#B91C1C;}
.badge.neutral {background: rgba(100,116,139,.15); color:#334155;}
.badge.warn {background: rgba(245,158,11,.18); color:#92400E;}
.cap {font-size:.8rem; line-height:1.35; margin-top:-.25rem;}
.small-note {font-size: .85rem; opacity: .75;}
@media (max-width: 760px) {
  .block-container {padding: 1.1rem 1rem 2.5rem;}
  .hero {padding: 1.35rem 1.25rem; border-radius: 3px 10px 10px 3px;}
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def result_card(label: str, conf: float, who: str) -> None:
    st.markdown(
        f'<div class="result"><div class="sub">{who}</div><div class="label">{label}</div>'
        f'<div class="sub">Keyakinan {conf * 100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="badge {kind}">{text}</span>'


def pct(x: float, nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}%"


def prob_chart(names: list[str], probs, title: str = "", height: int | None = None) -> go.Figure:
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)
    top = int(np.argmax(probs))
    fig = go.Figure(go.Bar(
        x=probs[order], y=[names[i] for i in order], orientation="h",
        marker_color=[PALETTE[0] if i == top else "#CBD5E1" for i in order],
        text=[f"{probs[i] * 100:.1f}%" for i in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    fig.update_layout(title=title, xaxis=dict(range=[0, 1.18], tickformat=".0%"), margin=dict(l=10, r=30, t=40 if title else 10, b=10),
                      height=height or max(170, 50 + 40 * len(names)), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def sidebar_data_controls() -> None:
    """Kolom folder dataset + tombol pindai ulang (dipakai semua halaman lewat sidebar)."""
    st.text_input("Folder dataset", value=str(config.DEFAULT_DATA_DIR), key="data_dir",
                  help="Folder berisi foto, satu subfolder per kelas (boleh ada train/ dan test/ di dalamnya).")
    if st.button("Pindai ulang folder", width="stretch"):
        st.session_state["scan_nonce"] = st.session_state.get("scan_nonce", 0) + 1
        _scan.clear()
        st.rerun()
