"""Prediksi banyak foto sekaligus: unggah banyak foto atau ambil sampel acak dari dataset."""
from __future__ import annotations

import base64
import io
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score

from . import ui
from .config import ARCH_LABEL, MODEL_COLOR

LOW_CONF = 0.60


@st.cache_data(show_spinner=False, max_entries=400)
def _thumb_blob(blob: bytes, size: int = 320) -> Image.Image:
    im = ui.load_image(io.BytesIO(blob))
    return ImageOps.fit(im, (size, size), method=Image.BILINEAR)


def _data_uri(im: Image.Image, size: int = 72) -> str:
    t = im.copy()
    t.thumbnail((size, size))
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _sample_ui(b: dict, df: pd.DataFrame) -> None:
    if not ui.need_data(df):
        return
    c = st.columns([2.4, 1.4, 1.8, 1.2, 1.2])
    cls_all = sorted(df["class_display"].unique())
    cls = c[0].multiselect("Kelas", cls_all, default=cls_all, key="ps_cls")
    per = c[1].number_input("Foto per kelas", 1, 200, 8, key="ps_per")
    part = c[2].selectbox("Dari bagian", ["Uji saja (disarankan)", "Semua foto"], key="ps_part",
                          help="Foto uji tidak pernah dilihat model saat latih, jadi ukuran kinerjanya adil.")
    seed = c[3].number_input("Seed", 0, 9999, 0, key="ps_seed")
    go_ = c[4].button("🎲 Ambil sampel", type="primary", width="stretch")
    if go_:
        v = df[df["class_display"].isin(cls)]
        if part.startswith("Uji"):
            v = v[v["split"] == "test"] if (v["split"] == "test").any() else v
            if not (df["split"] == "test").any():
                st.warning("Foto uji tidak dikenali di folder ini, jadi sampel diambil dari semua foto.")
        picks = [g.sample(n=min(int(per), len(g)), random_state=int(seed)) for _, g in v.groupby("class_display")]
        s = pd.concat(picks) if picks else v.head(0)
        st.session_state["pred_sample"] = s[["path", "fname", "class_display", "true_idx", "split"]].to_dict("records")
    n = len(st.session_state.get("pred_sample", []))
    st.caption(f"Sampel saat ini: **{n}** foto." if n else "Klik **Ambil sampel** untuk memilih foto acak.")


def render() -> None:
    ui.hero("🔮 Prediksi Banyak Foto", "Unggah banyak foto sekaligus atau ambil sampel dari dataset, bandingkan kedua model, lalu unduh hasilnya.")
    b = ui.require()
    if b is None:
        return

    all_archs = ui.archs(b)
    c = st.columns([1.2, 1.8])
    src = c[0].radio("Sumber foto", ["Unggah foto", "Sampel acak dari dataset"], key="pred_src")
    choice = c[1].radio("Model", ["Kedua model"] + [ARCH_LABEL.get(a, a) for a in all_archs], horizontal=True, key="pred_model")
    use = all_archs if choice == "Kedua model" else [a for a in all_archs if ARCH_LABEL.get(a, a) == choice]

    items: list[dict] = []   # name, src (bytes/path), true_idx, split
    if src == "Unggah foto":
        files = st.file_uploader("Pilih foto (boleh banyak sekaligus, jpg/png/webp)", type=ui.IMG_TYPES, accept_multiple_files=True, key="pred_up")
        if not files:
            st.info("Seret banyak foto ke kotak di atas. Foto yang dikirim tidak punya label, jadi hanya prediksi yang ditampilkan.")
            return
        if len(files) > 300:
            st.warning(f"{len(files)} foto diunggah; hanya 300 pertama yang diproses supaya tetap cepat.")
            files = files[:300]
        for f in files:
            items.append({"name": f.name, "src": f.getvalue(), "true_idx": None, "split": ""})
    else:
        df = ui.dataset(b)
        _sample_ui(b, df)
        for r in st.session_state.get("pred_sample", []):
            items.append({"name": r["fname"], "src": r["path"], "true_idx": (None if pd.isna(r["true_idx"]) else int(r["true_idx"])),
                          "split": r["split"], "cls": r["class_display"]})
        if not items:
            return

    # ------------------------------------------------------------------ prediksi
    prog = st.progress(0.0, text="Memprediksi...")
    try:
        probs = ui.predict_many(b, [it["src"] for it in items], use, progress=prog)
    except Exception as e:  # noqa: BLE001
        prog.empty()
        st.error(f"Ada foto yang tidak bisa dibaca: {type(e).__name__}: {e}")
        return
    prog.empty()

    names = ui.cnames(b)
    n = len(items)
    rows = []
    for i, it in enumerate(items):
        row = {"Foto": None, "Nama": it["name"]}
        if it["true_idx"] is not None:
            row["Label dataset"] = names[it["true_idx"]]
        preds = []
        for a in use:
            p = probs[a][i]
            k = int(np.argmax(p))
            preds.append(k)
            row[ARCH_LABEL.get(a, a)] = names[k]
            row[f"{ARCH_LABEL.get(a, a)} yakin"] = float(p[k])
        diff = len(use) == 2 and preds[0] != preds[1]
        low = min(float(np.max(probs[a][i])) for a in use) < LOW_CONF
        row["Status"] = "⚠ model berbeda" if diff and not low else ("⚠ berbeda & ragu" if diff else ("⚠ keyakinan rendah" if low else "✓"))
        rows.append(row)
    res = pd.DataFrame(rows)
    thumbs = [_thumb_blob(it["src"]) if isinstance(it["src"], (bytes, bytearray)) else ui.thumb(it["src"], ui.mtime(it["src"])) for it in items]
    res["Foto"] = [_data_uri(t) for t in thumbs]

    # ------------------------------------------------------------------ ringkasan
    st.subheader(f"Ringkasan ({n} foto)")
    m = st.columns(3 + (len(use) if all(it["true_idx"] is not None for it in items) else 0))
    m[0].metric("Foto diproses", n)
    if len(use) == 2:
        agree = float((~res["Status"].str.contains("berbeda")).mean())
        m[1].metric("Kedua model sepakat", ui.pct(agree))
    m[2].metric("Perlu dicek", int(res["Status"].str.startswith("⚠").sum()), help=f"Model tidak sepakat atau keyakinan di bawah {LOW_CONF:.0%}.")
    known = all(it["true_idx"] is not None for it in items)
    if known:
        y = np.array([it["true_idx"] for it in items])
        for col, a in zip(m[3:], use):
            pr = probs[a].argmax(1)
            col.metric(f"Akurasi {ARCH_LABEL.get(a, a)}", ui.pct(accuracy_score(y, pr)),
                       f"macro-F1 {f1_score(y, pr, average='macro', labels=list(range(len(names))), zero_division=0):.3f}", delta_color="off")
        ntrain = sum(1 for it in items if it["split"] == "train")
        if ntrain:
            st.warning(f"{ntrain} dari {n} foto sampel ini adalah **foto latih**; akurasinya optimis. Ambil sampel dari bagian 'Uji' untuk ukuran yang adil.", icon="⚠️")
        elif n < 60:
            st.caption("Sampel kecil: angka akurasi di atas hanya gambaran kasar (selisih beberapa foto bisa mengubahnya banyak).")

    fig = go.Figure()
    for a in use:
        cnt = pd.Series(probs[a].argmax(1)).value_counts().reindex(range(len(names)), fill_value=0)
        fig.add_bar(x=names, y=cnt.values, name=ARCH_LABEL.get(a, a), marker_color=MODEL_COLOR.get(a, "#4F46E5"))
    if known:
        cnt = pd.Series([it["true_idx"] for it in items]).value_counts().reindex(range(len(names)), fill_value=0)
        fig.add_bar(x=names, y=cnt.values, name="Label dataset", marker_color="#CBD5E1")
    fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="jumlah foto",
                      legend=dict(orientation="h", y=1.15), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, key="pred_summary")

    # ------------------------------------------------------------------ tabel
    st.subheader("Tabel hasil")
    only = st.checkbox("Hanya yang perlu dicek (model tidak sepakat atau keyakinan rendah)", key="pred_only")
    view = res[res["Status"].str.startswith("⚠")] if only else res
    cfg = {"Foto": st.column_config.ImageColumn("Foto", width="small")}
    for a in use:
        cfg[f"{ARCH_LABEL.get(a, a)} yakin"] = st.column_config.ProgressColumn("yakin", min_value=0, max_value=1, format="percent", width="small")
    st.dataframe(view, column_config=cfg, hide_index=True, row_height=56, height=min(620, 60 + 58 * len(view)), width="stretch")

    out = res.drop(columns=["Foto"]).copy()
    for a in use:
        for j, nm in enumerate(names):
            out[f"{ARCH_LABEL.get(a, a)}: P({nm})"] = np.round(probs[a][:, j], 4)
    st.download_button("⬇️ Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"), file_name="hasil_prediksi_ayam.csv", mime="text/csv")

    # ------------------------------------------------------------------ kartu + Grad-CAM
    st.subheader("Kartu per foto")
    cam_on = st.toggle("Tampilkan Grad-CAM", value=False, key="pred_cam", help="Peta panas bagian foto yang paling memengaruhi keputusan tiap model.")
    idxs = [i for i in range(n) if (not only) or res.iloc[i]["Status"].startswith("⚠")]
    per = 12
    pages = max(1, math.ceil(len(idxs) / per))
    pg = st.number_input("Halaman kartu", 1, pages, 1, key="pred_card_page") if pages > 1 else 1
    for chunk_start in range(0, len(idxs[(pg - 1) * per: pg * per]), 4):
        sub = idxs[(pg - 1) * per: pg * per][chunk_start: chunk_start + 4]
        cols = st.columns(4)
        for col, i in zip(cols, sub):
            it = items[i]
            with col:
                st.image(thumbs[i], width="stretch")
                lines = [f"<b>{it['name']}</b>"]
                if it["true_idx"] is not None:
                    lines.append(f"label: {names[it['true_idx']]}")
                for a in use:
                    p = probs[a][i]
                    k = int(np.argmax(p))
                    okk = it["true_idx"] is not None and k == it["true_idx"]
                    kind = "neutral" if it["true_idx"] is None else ("ok" if okk else "bad")
                    lines.append(ui.badge(f"{ARCH_LABEL.get(a, a)[:6]}: {names[k]} {p[k] * 100:.0f}%", kind))
                st.markdown(f'<div class="cap">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
                if cam_on:
                    for a in use:
                        if isinstance(it["src"], (bytes, bytearray)):
                            ov, k, pr = ui.cam_blob(bytes(it["src"]), a, -1, b["stamp"])
                        else:
                            ov, k, pr = ui.cam_path(it["src"], ui.mtime(it["src"]), a, -1, b["stamp"])
                        st.image(ov, caption=f"{ARCH_LABEL.get(a, a)} → {names[k]}", width="stretch")
