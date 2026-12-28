"""Grad-CAM: lihat bagian foto yang paling memengaruhi keputusan model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import ui
from .config import ARCH_LABEL


def _cam_row(b: dict, img_small, caption: str, getter, use: list[str], tgt: int) -> None:
    cols = st.columns(len(use) + 1)
    cols[0].image(img_small, caption=caption, width="stretch")
    for col, a in zip(cols[1:], use):
        ov, idx, pr = getter(a, tgt)
        col.image(ov, caption=f"{ARCH_LABEL.get(a, a)}: {ui.cname(b, idx)} ({pr[idx] * 100:.0f}%)", width="stretch")


def render() -> None:
    ui.hero("🔥 Grad-CAM", "Peta panas bagian foto yang paling memengaruhi keputusan model. Merah/kuning = berpengaruh besar.")
    b = ui.require()
    if b is None:
        return
    use = ui.archs(b)
    names = ui.cnames(b)

    src = st.radio("Sumber foto", ["Unggah satu foto", "Pilih dari dataset", "Galeri per kelas (banyak foto)"], horizontal=True, key="cam_src")

    if src != "Galeri per kelas (banyak foto)":
        choice = st.selectbox("Jelaskan untuk kelas", ["Kelas yang diprediksi model"] + names, key="cam_target")
        tgt = -1 if choice.startswith("Kelas yang") else names.index(choice)
        st.caption("Memilih kelas lain menjawab: 'bagian mana yang membuat model condong ke kelas itu?'")

    if src == "Unggah satu foto":
        f = st.file_uploader("Foto", type=ui.IMG_TYPES, key="cam_up")
        if f is None:
            st.info("Unggah satu foto untuk melihat Grad-CAM kedua model.")
            return
        blob = f.getvalue()
        img = ui.load_image(__import__("io").BytesIO(blob))
        _cam_row(b, ui.resize_for_model(img, b["img_size"]), f.name, lambda a, t: ui.cam_blob(blob, a, t, b["stamp"]), use, tgt)

    elif src == "Pilih dari dataset":
        df = ui.dataset(b)
        if not ui.need_data(df):
            return
        c = st.columns([1.4, 1.4, 3])
        cls = c[0].selectbox("Kelas", sorted(df["class_display"].unique()), key="cam_cls")
        part = c[1].selectbox("Bagian", ["Semua", "Uji", "Validasi", "Latih"], key="cam_part")
        v = df[df["class_display"] == cls]
        if part != "Semua":
            inv = {v_: k for k, v_ in ui.SPLIT_LABEL.items()}
            v = v[v["split"] == inv[part]]
        if v.empty:
            st.info("Tidak ada foto untuk kombinasi ini.")
            return
        fname = c[2].selectbox(f"Foto ({len(v)} tersedia)", v["rel"].tolist(), key="cam_file")
        r = v[v["rel"] == fname].iloc[0]
        img = ui.load_image(r["path"])
        mt = ui.mtime(r["path"])
        _cam_row(b, ui.resize_for_model(img, b["img_size"]), f"{r['class_display']} · {ui.SPLIT_LABEL.get(r['split'], '-')}",
                 lambda a, t: ui.cam_path(r["path"], mt, a, t, b["stamp"]), use, tgt)
        if r["split"] == "train":
            st.caption("Foto ini termasuk data latih.")

    else:
        df = ui.dataset(b)
        if not ui.need_data(df):
            return
        c = st.columns([1.6, 1.2, 1.6, 1.2])
        cls_all = ["Semua kelas"] + sorted(df["class_display"].unique())
        cls = c[0].selectbox("Kelas", cls_all, key="camg_cls")
        n = c[1].selectbox("Jumlah foto", [4, 6, 8, 12], index=1, key="camg_n")
        part = c[2].selectbox("Bagian", ["Uji (disarankan)", "Semua"], key="camg_part")
        only_wrong = st.checkbox("Hanya foto yang salah diprediksi minimal satu model (dari data uji)", key="camg_wrong",
                                 disabled=not len(b["test_pred"]))
        if c[3].button("🎲 Ambil lagi", width="stretch"):
            st.session_state["camg_seed"] = st.session_state.get("camg_seed", 0) + 1
        v = df if cls == "Semua kelas" else df[df["class_display"] == cls]
        if part.startswith("Uji") and (v["split"] == "test").any():
            v = v[v["split"] == "test"]
        if only_wrong and len(b["test_pred"]):
            tp = b["test_pred"]
            bad = set(tp[(tp[[f"{a}_pred" for a in use]].ne(tp["true"], axis=0)).any(axis=1)]["key"])
            v = v[v["key"].isin(bad)]
        if v.empty:
            st.info("Tidak ada foto untuk kombinasi ini.")
            return
        v = v.sample(n=min(n, len(v)), random_state=st.session_state.get("camg_seed", 0))
        st.caption("Tiap baris: foto asli, lalu Grad-CAM untuk kelas yang diprediksi tiap model. Judul hijau/merah = benar/salah menurut label folder.")
        for r in v.itertuples():
            img = ui.load_image(r.path)
            mt = ui.mtime(r.path)
            cols = st.columns(len(use) + 1)
            cols[0].image(ui.resize_for_model(img, b["img_size"]), caption=f"{r.class_display} · {ui.SPLIT_LABEL.get(r.split, '-')} · {r.fname}", width="stretch")
            for col, a in zip(cols[1:], use):
                ov, idx, pr = ui.cam_path(r.path, mt, a, -1, b["stamp"])
                ok = (r.true_idx is not None and not pd.isna(r.true_idx) and idx == int(r.true_idx))
                col.image(ov, width="stretch")
                col.markdown(ui.badge(f"{ARCH_LABEL.get(a, a)}: {ui.cname(b, idx)} {pr[idx] * 100:.0f}%", "ok" if ok else "bad"), unsafe_allow_html=True)

    with st.expander("Cara membaca Grad-CAM dan keterbatasannya"):
        st.markdown(
            "- **Cara kerja singkat:** diambil lapisan konvolusi terakhir (peta fitur 7×7 pada gambar 224 px). Bobot tiap kanal = rata-rata gradien skor kelas "
            "terhadap kanal itu, lalu dijumlahkan, dipotong nilai negatifnya, dan diperbesar ke ukuran foto.\n"
            "- **Analogi:** seperti menyorotkan senter ke area foto yang paling membuat model berkata 'ini kelas X'.\n"
            "- **Yang diharapkan:** panas jatuh di kotoran/feses. **Waspada** bila panas ada di lantai, alas, bayangan, atau tangan, "
            "karena model mungkin belajar latar yang kebetulan berbeda antar kelas.\n"
            "- **Keterbatasan:** resolusi peta kasar (7×7), hanya menunjukkan *di mana* model melihat, bukan *kenapa* ciri itu berarti, "
            "dan bukan bukti sebab-akibat penyakit."
        )
