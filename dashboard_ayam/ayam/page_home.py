"""Beranda: ringkasan dataset, ketidakseimbangan kelas, dan perbandingan dua model."""
from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import ui
from .config import ARCH_LABEL

HIJAU, KUNING, MERAH = "#3D6548", "#D6A342", "#B85C3C"
LOGO_PATH = Path(__file__).resolve().parents[1] / "assets" / "logo_ayam.jpeg"

# Warna teks mengikuti tema Streamlit, jadi aman untuk mode terang maupun gelap.
CSS = f"""
<style>
.st-key-home-hero {{background:#294735; border-left:6px solid {KUNING};
  border-radius:3px 12px 12px 3px; padding:18px 24px; margin-bottom:24px;
  box-shadow:0 7px 18px rgba(46,53,45,.09);}}
.st-key-home-hero [data-testid="stImage"] {{display:flex; justify-content:center;}}
.st-key-home-hero [data-testid="stImage"] img {{display:block; border:2px solid {KUNING};
  border-radius:10px; background:#FBF9F2; padding:5px;}}
.home-hero-copy .eyebrow {{margin-bottom:10px; color:#E8C77F;
  font-size:.72rem; letter-spacing:.14em; font-weight:700; text-transform:uppercase;}}
.home-hero-copy h1 {{color:#fff; font-size:clamp(1.7rem,3.2vw,2.45rem);
  line-height:1.16; margin:0 0 10px; padding:0;}}
.home-hero-copy p {{margin:0; max-width:66ch; color:rgba(255,255,255,.86); font-size:1rem; line-height:1.65;}}
.fitur {{display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:14px; margin:4px 0 24px;}}
@media (max-width: 760px) {{
  .st-key-home-hero {{padding: 14px;}}
  .st-key-home-hero [data-testid="stImage"] img {{max-width: 100px;}}
  .home-hero-copy h1 {{font-size: 1.55rem;}}
}}
.fitur > div {{min-height:176px; border:1px solid #DAD5C5; border-top:3px solid {HIJAU};
  border-radius:5px 5px 10px 10px; padding:18px; background:#FBF9F2;
  transition:background .16s ease,border-color .16s ease;}}
.fitur > div:hover {{background:#FFFDF7; border-color:#B8B39F;}}
.fitur span {{display:inline-block; color:{HIJAU}; font-size:.75rem; letter-spacing:.12em; font-weight:750;}}
.fitur b {{display:block; margin:16px 0 6px; font-size:1.02rem; color:#303C32;}}
.fitur p {{margin:0; font-size:.9rem; line-height:1.6; color:#6C7065;}}
.bobot {{display:inline-block; border:1px solid rgba(214,163,66,.48); background:#F6EFD9;
  color:#5D481F; border-radius:5px; padding:5px 10px; margin:0 6px 8px 0; font-size:.88rem;}}
</style>
"""

FITUR = [
    ("01", "Galeri dataset", "Telusuri foto per kelas dan per bagian data, lihat hasil prediksi, dan buka detail foto."),
    ("02", "Prediksi foto", "Bandingkan hasil dua model pada foto yang diunggah, lalu unduh ringkasannya."),
    ("03", "Peta perhatian", "Gunakan Grad-CAM untuk melihat bagian foto yang memengaruhi keputusan model."),
    ("04", "Evaluasi model", "Tinjau confusion matrix, recall per kelas, dan kurva pelatihan."),
]


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    with st.container(key="home-hero"):
        logo_col, intro_col = st.columns([1.15, 4.85], vertical_alignment="center")
        with logo_col:
            st.image(str(LOGO_PATH), width=150)
        with intro_col:
            st.markdown(
                '<div class="home-hero-copy"><div class="eyebrow">Kesehatan unggas · analisis citra</div>'
                "<h1>Klasifikasi Penyakit Ayam</h1>"
                "<p>Analisis foto feses dengan MobileNetV2 dan EfficientNetB0. "
                "Bandingkan hasil, telusuri data, dan periksa area yang memengaruhi prediksi.</p></div>",
                unsafe_allow_html=True,
            )
    b = ui.require()
    if b is None:
        return
    meta, mets = b["meta"], b["metrics"]["models"]
    counts = meta["counts"]
    cn = b["classes"]
    names = ui.cnames(b)
    total = meta["dedupe"]["sisa"]
    mino = meta["minority_class"]
    n_min = sum(counts[s][mino] for s in ("train", "val", "test"))
    best = max(mets, key=lambda a: mets[a]["macro_f1"])

    c = st.columns(4)
    c[0].metric("Foto dipakai", f"{total:,}".replace(",", "."), help="Setelah foto duplikat persis dibuang.", border=True)
    c[1].metric("Kelas", len(cn), border=True)
    c[2].metric("Rasio ketidakseimbangan", f"{meta['imbalance_ratio']:.1f} : 1",
                help="Kelas terbanyak dibanding kelas tersedikit.", border=True)
    c[3].metric("Macro-F1 terbaik (uji)", f"{mets[best]['macro_f1']:.3f}", ARCH_LABEL.get(best, best),
                delta_color="off", border=True)

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Sebaran kelas")
        fig = go.Figure()
        for sp, lab, col in [("train", "Latih", HIJAU), ("val", "Validasi", KUNING), ("test", "Uji", MERAH)]:
            fig.add_bar(y=names, x=[counts[sp][c_] for c_ in cn], name=lab, orientation="h", marker_color=col,
                        hovertemplate="%{y}: %{x} foto<extra>" + lab + "</extra>")
        fig.update_layout(barmode="stack", height=340, bargap=0.3, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.12, traceorder="normal"), xaxis_title="jumlah foto",
                          yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, key="home_dist")
        st.warning(
            f"Kelas paling sedikit: **{ui.display_name(mino)}** ({n_min} foto, {n_min / total:.0%} dari total). "
            "Model yang malas bisa tetap berakurasi tinggi hanya dengan mengabaikan kelas ini, "
            "makanya metrik utamanya **macro-F1** dan recall per kelas, bukan akurasi saja.", icon="⚠️"
        )
    with right:
        st.subheader("Perbandingan model (data uji)")
        rmino = f"Recall {ui.display_name(mino)}"
        tab = {}
        for m in mets.values():
            tab[m["label"]] = {
                "Akurasi": f"{m['accuracy']:.3f}", "Macro-F1": f"{m['macro_f1']:.3f}",
                "Akurasi seimbang": f"{m['balanced_acc']:.3f}", rmino: f"{m['per_class'][mino]['recall']:.3f}",
                "Parameter (juta)": f"{m['params_m']:.2f}", "Waktu per foto di CPU (ms)": f"{m['ms_per_image_cpu']:.1f}",
            }
        st.dataframe(pd.DataFrame(tab), width="stretch")
        st.caption("Satu kali pelatihan dengan satu pembagian data (seed tetap). Selisih kecil antar model belum tentu "
                   "bermakna. Detail dan perbandingan dengan/tanpa class weight ada di menu **Evaluasi**.")
        st.markdown("**Bobot kelas** (kelas sedikit dihukum lebih berat saat salah)")
        st.markdown("".join(f'<span class="bobot">{escape(ui.display_name(k))} × {v:.2f}</span>'
                            for k, v in meta["class_weights"].items()), unsafe_allow_html=True)

    st.subheader("Jelajahi alat penelitian")
    st.markdown('<div class="fitur">' + "".join(
        f'<div><span>{nomor} / 04</span><b>{judul}</b><p>{isi}</p></div>' for nomor, judul, isi in FITUR
    ) + "</div>", unsafe_allow_html=True)

    cols = st.columns(2)
    with cols[0].container(border=True):
        st.markdown("**Status hasil latih**")
        st.markdown(f"✅ Model: {', '.join(m['label'] for m in meta['models'].values())}")
        st.markdown(f"✅ Dilatih: {meta['created']} (torch {meta['versions']['torch'].split('+')[0]}), "
                    f"ukuran gambar {b['img_size']} px")
        tp = b["test_pred"]
        st.markdown(("✅" if len(tp) else "⚪") + f" Prediksi data uji tersimpan: {len(tp)} foto")
    with cols[1].container(border=True):
        st.markdown("**Status foto dataset**")
        df = ui.dataset(b)
        if len(df):
            jumlah = f"{len(df):,}".replace(",", ".")
            st.markdown(f"✅ Ditemukan **{jumlah}** foto di `{ui.data_dir()}`")
            known = (df["split"] != "").mean()
            st.markdown(("✅" if known > 0.9 else "⚠️") + f" {known:.0%} foto dikenali di pembagian latih/val/uji dari Colab")
            if known < 0.9:
                st.caption("Kalau rendah, kemungkinan isi folder ini berbeda dari dataset yang dipakai di Colab. "
                           "Prediksi tetap jalan, tetapi label 'foto latih/uji' tidak bisa dipastikan.")
        else:
            st.markdown(f"⚪ Foto dataset belum ada di `{ui.data_dir()}` (menu Galeri butuh ini; menu Prediksi tidak).")

    st.info("Alat ini untuk **pembelajaran/penelitian**, bukan alat diagnosis dokter hewan. Model hanya mengenali "
            "empat kelas pada foto sejenis dataset latih, dan foto dari kondisi lain (cahaya, kamera, alas) bisa "
            "memberi hasil keliru.", icon="ℹ️")