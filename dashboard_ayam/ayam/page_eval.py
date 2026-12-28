"""Evaluasi: metrik, matriks konfusi, kurva latih, pengaruh class weight, ukuran dan kecepatan."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import config, ui
from .config import ARCH_LABEL, MODEL_COLOR


def _layout(fig: go.Figure, h: int = 340, **kw) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


def render() -> None:
    ui.hero("📈 Evaluasi", "Kinerja kedua model pada data uji yang tidak pernah dilihat saat pelatihan.")
    b = ui.require()
    if b is None:
        return
    mets, abl, meta = b["metrics"]["models"], b["metrics"].get("ablasi", {}), b["meta"]
    names, classes = ui.cnames(b), b["classes"]
    mino = meta["minority_class"]
    t = st.tabs(["Ringkasan", "Per kelas", "Matriks konfusi", "Kurva latih", "Efek class weight", "Ukuran & kecepatan", "Cara membaca"])

    # ------------------------------------------------------------------ ringkasan
    with t[0]:
        rows = [{"Model": m["label"], "Akurasi": m["accuracy"], "Macro-F1": m["macro_f1"], "Weighted-F1": m["weighted_f1"],
                 "Akurasi seimbang": m["balanced_acc"], f"Recall {ui.display_name(mino)}": m["per_class"][mino]["recall"]} for m in mets.values()]
        df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(df.style.format("{:.4f}").highlight_max(axis=0, color="#DDF5E8"), width="stretch")
        fig = go.Figure()
        for a, m in mets.items():
            fig.add_bar(x=["Akurasi", "Macro-F1", "Akurasi seimbang", f"Recall {ui.display_name(mino)}"],
                        y=[m["accuracy"], m["macro_f1"], m["balanced_acc"], m["per_class"][mino]["recall"]],
                        name=m["label"], marker_color=MODEL_COLOR.get(a), text=[f"{v:.3f}" for v in
                        [m["accuracy"], m["macro_f1"], m["balanced_acc"], m["per_class"][mino]["recall"]]], textposition="outside")
        _layout(fig, 360, barmode="group", yaxis=dict(range=[0, 1.12]), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, key="ev_sum")
        n_test = sum(meta["counts"]["test"].values())
        st.caption(f"Data uji: {n_test} foto ({', '.join(f'{ui.display_name(k)} {v}' for k, v in meta['counts']['test'].items())}). "
                   "Satu pelatihan, satu pembagian data: selisih kecil antar model tidak bisa dianggap pasti.")

    # ------------------------------------------------------------------ per kelas
    with t[1]:
        st.markdown("**Recall, precision, F1 per kelas**")
        recs = []
        for a, m in mets.items():
            for c, nm in zip(classes, names):
                pc = m["per_class"][c]
                recs.append({"Model": m["label"], "Kelas": nm, "Precision": pc["precision"], "Recall": pc["recall"], "F1": pc["f1"], "Jumlah foto uji": pc["support"]})
        st.dataframe(pd.DataFrame(recs).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}), hide_index=True, width="stretch")
        fig = go.Figure()
        for a, m in mets.items():
            fig.add_bar(x=names, y=[m["per_class"][c]["recall"] for c in classes], name=m["label"], marker_color=MODEL_COLOR.get(a))
        _layout(fig, 320, barmode="group", yaxis=dict(range=[0, 1.1], title="recall"), legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, key="ev_rec")
        st.caption("Recall = dari semua foto kelas X yang sebenarnya, berapa yang ketemu. Precision = dari semua foto yang ditebak X, berapa yang benar. "
                   "Kelas dengan sedikit foto uji punya angka yang loncat-loncat (1 foto salah bisa menggeser recall banyak).")

    # ------------------------------------------------------------------ konfusi
    with t[2]:
        c = st.columns([1.5, 1.5, 3])
        pick = c[0].selectbox("Model", [m["label"] for m in mets.values()], key="ev_cm_model")
        norm = c[1].toggle("Tampilkan persen per baris", value=True, key="ev_cm_norm")
        a = next(k for k, m in mets.items() if m["label"] == pick)
        cm = np.array(mets[a]["confusion_matrix"])
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        z = cmn if norm else cm
        txt = [[f"{cm[i, j]}<br>({cmn[i, j]:.0%})" for j in range(len(names))] for i in range(len(names))]
        fig = go.Figure(go.Heatmap(z=z, x=names, y=names, text=txt, texttemplate="%{text}", colorscale="Blues",
                                   zmin=0, zmax=1 if norm else None, hovertemplate="sebenarnya %{y}<br>diprediksi %{x}<br>%{text}<extra></extra>"))
        _layout(fig, 430, xaxis=dict(title="diprediksi", side="bottom"), yaxis=dict(title="sebenarnya", autorange="reversed"))
        st.plotly_chart(fig, key="ev_cm")
        conf = [(names[i], names[j], int(cm[i, j])) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j] > 0]
        conf.sort(key=lambda x: -x[2])
        st.markdown("**Kesalahan terbanyak**")
        if conf:
            st.dataframe(pd.DataFrame(conf[:8], columns=["Sebenarnya", "Diprediksi sebagai", "Jumlah foto"]), hide_index=True, width="stretch")
        else:
            st.success("Tidak ada kesalahan di data uji untuk model ini.")

    # ------------------------------------------------------------------ kurva
    with t[3]:
        hist = b["history"]
        if not hist:
            st.info("history.json tidak ditemukan.")
        else:
            cols = st.columns(len(hist))
            for col, (a, h) in zip(cols, hist.items()):
                ep = list(range(1, len(h["train_loss"]) + 1))
                fig = go.Figure()
                fig.add_scatter(x=ep, y=h["train_loss"], name="loss latih", line=dict(color="#4F46E5"))
                fig.add_scatter(x=ep, y=h["val_loss"], name="loss validasi", line=dict(color="#EF4444"))
                fig.add_scatter(x=ep, y=h["val_macro_f1"], name="macro-F1 validasi", line=dict(color="#10B981", dash="dash"), yaxis="y2")
                fig.add_vline(x=h["best_epoch"], line_dash="dot", line_color="gray", annotation_text="terbaik")
                _layout(fig, 360, title=ARCH_LABEL.get(a, a), xaxis_title="epoch", yaxis=dict(title="loss"),
                        yaxis2=dict(overlaying="y", side="right", range=[0, 1.02], title="macro-F1"), legend=dict(orientation="h", y=-0.25))
                col.plotly_chart(fig, key=f"ev_curve_{a}")
            st.caption("Garis titik = epoch dengan macro-F1 validasi terbaik; bobot epoch itulah yang dipakai. Jika loss validasi naik sementara loss latih turun, itu tanda overfitting.")

    # ------------------------------------------------------------------ ablasi
    with t[4]:
        if not abl:
            st.info("Pelatihan di Colab dijalankan dengan `RUN_ABLASI = False`, jadi tidak ada pembanding tanpa class weight.")
        else:
            rows = []
            for a, m in mets.items():
                rows.append({"Model": m["label"], "Strategi": "dengan class weight", "Akurasi": m["accuracy"], "Macro-F1": m["macro_f1"],
                             f"Recall {ui.display_name(mino)}": m["per_class"][mino]["recall"]})
                k = f"{a}_tanpa_bobot"
                if k in abl:
                    mm = abl[k]
                    rows.append({"Model": m["label"], "Strategi": "tanpa bobot", "Akurasi": mm["accuracy"], "Macro-F1": mm["macro_f1"],
                                 f"Recall {ui.display_name(mino)}": mm["per_class"][mino]["recall"]})
            st.dataframe(pd.DataFrame(rows).style.format({"Akurasi": "{:.4f}", "Macro-F1": "{:.4f}", f"Recall {ui.display_name(mino)}": "{:.3f}"}),
                         hide_index=True, width="stretch")
            fig = go.Figure()
            for strat, col in [("dengan class weight", "#4F46E5"), ("tanpa bobot", "#CBD5E1")]:
                sub = [r for r in rows if r["Strategi"] == strat]
                fig.add_bar(x=[r["Model"] for r in sub], y=[r["Macro-F1"] for r in sub], name=strat, marker_color=col,
                            text=[f"{r['Macro-F1']:.3f}" for r in sub], textposition="outside")
            _layout(fig, 320, barmode="group", yaxis=dict(range=[0, 1.12], title="macro-F1"), legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig, key="ev_abl")
            st.caption("Class weight tidak otomatis lebih baik: pada data yang tidak terlalu timpang selisihnya bisa kecil atau bahkan negatif. "
                       "Lihat kolom recall kelas tersedikit: itulah yang seharusnya terbantu. Satu seed saja, jadi jangan menyimpulkan terlalu jauh.")

    # ------------------------------------------------------------------ ukuran
    with t[5]:
        rows = [{"Model": m["label"], "Parameter (juta)": m["params_m"], "Ukuran berkas (MB)": m["size_mb"], "Waktu per foto di CPU (ms)": m["ms_per_image_cpu"],
                 "Epoch terbaik": m["best_epoch"], "Waktu latih (detik)": m["train_seconds"]} for m in mets.values()]
        st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
        st.caption("Kecepatan diukur di CPU mesin Colab untuk satu foto; di laptopmu angkanya berbeda. Waktu latih tergantung GPU yang didapat.")
        figs = sorted((config.MODELS_DIR / "figures").glob("*.png"))
        if figs:
            with st.expander("Gambar hasil dari notebook Colab"):
                for p in figs:
                    st.image(str(p), caption=p.stem.replace("_", " "), width="stretch")

    # ------------------------------------------------------------------ cara membaca
    with t[6]:
        st.markdown(
            "**Metrik.** Akurasi = persen tebakan benar. *Macro-F1* = rata-rata F1 tiap kelas dengan bobot sama, jadi kelas sedikit sama pentingnya "
            "(ini metrik utama). *Akurasi seimbang* = rata-rata recall per kelas.\n\n"
            "**Data tidak seimbang.** Bayangkan ujian dengan 93 soal mudah dan 7 soal sulit: menebak asal bisa tetap bernilai 93. "
            "Karena itu kita lihat recall kelas tersedikit, dan melatih dengan *class weight* (salah di kelas sedikit dihukum lebih berat).\n\n"
            "**Keterbatasan penting:**\n"
            "- Pembagian acak bisa menaruh foto yang sangat mirip (kotoran yang sama, difoto beberapa kali) di latih dan uji, sehingga nilai bisa terlalu optimis. "
            "Hanya duplikat persis yang dibuang.\n"
            "- Satu kali pelatihan dan satu seed: selisih kecil antar model bukan bukti satu model lebih baik.\n"
            "- Foto dari peternakan lain, kamera lain, atau cahaya berbeda bisa jauh lebih sulit; hasil di sini tidak otomatis berlaku di sana.\n"
            "- Ini alat belajar/penelitian, bukan diagnosis dokter hewan."
        )
