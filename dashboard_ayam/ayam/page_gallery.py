"""Galeri dataset: telusuri semua foto, saring per kelas/bagian/salah-prediksi, buka detail satu foto."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import streamlit as st

from . import ui
from .config import ARCH_LABEL, MODEL_COLOR, canon

SPLIT_ORDER = ["train", "val", "test", ""]


def _reset_page() -> None:
    st.session_state["gal_page"] = 1


def _open_detail(path: str) -> None:
    st.session_state["gal_detail"] = path


def _close_detail() -> None:
    st.session_state.pop("gal_detail", None)


def _test_lookup(b: dict):
    """key -> baris prediksi uji (dari Colab), plus cadangan lewat (kelas, namafile)."""
    tp = b["test_pred"]
    if not len(tp):
        return {}, {}
    rows = {r["key"]: r for r in tp.to_dict("records")}
    tail: dict = {}
    for k, r in rows.items():
        parts = k.split("/")
        tail.setdefault((canon(parts[-2]) if len(parts) > 1 else "", parts[-1]), []).append(r)
    return rows, {t: v[0] for t, v in tail.items() if len(v) == 1}


def _badges(arch_rows: dict[str, tuple[int, float]], true_idx, split: str) -> str:
    out = []
    if true_idx is not None and isinstance(true_idx, float) and math.isnan(true_idx):
        true_idx = None
    for a, (pi, conf) in arch_rows.items():
        ok = true_idx is not None and pi == int(true_idx)
        kind = "ok" if ok else ("bad" if true_idx is not None else "neutral")
        out.append(ui.badge(f"{ARCH_LABEL.get(a, a)[:6]} {'✓' if ok else '✗'} {conf * 100:.0f}%", kind))
    if split == "train":
        out.append(ui.badge("dipakai melatih", "warn"))
    return " ".join(out)


def _detail_panel(b: dict, df: pd.DataFrame, path: str) -> None:
    row = df[df["path"] == path]
    if row.empty:
        _close_detail()
        return
    r = row.iloc[0]
    with st.container(border=True):
        top = st.columns([6, 1])
        top[0].subheader(f"Detail foto: {r['fname']}")
        top[1].button("Tutup ✕", on_click=_close_detail, width="stretch")
        c1, c2 = st.columns([1, 2.2])
        img = ui.load_image(path)
        with c1:
            st.image(img, width="stretch")
            st.markdown(f"**Label dataset:** {r['class_display']}  \n**Bagian:** {ui.SPLIT_LABEL.get(r['split'], '-')}  \n"
                        f"**Ukuran asli:** {img.width}×{img.height} px")
            if r["split"] == "train":
                st.warning("Foto ini dipakai untuk **melatih** model, jadi prediksinya terlalu optimis sebagai ukuran kinerja.", icon="⚠️")
            elif r["split"] == "":
                st.caption("Bagian (latih/val/uji) tidak dikenali untuk foto ini.")
        use = ui.archs(b)
        probs = ui.predict_many(b, [path], use)
        with c2:
            cols = st.columns(len(use))
            for col, a in zip(cols, use):
                p = probs[a][0]
                i = int(np.argmax(p))
                with col:
                    ui.result_card(ui.cname(b, i), float(p[i]), ARCH_LABEL.get(a, a))
                    st.plotly_chart(ui.prob_chart(ui.cnames(b), p), key=f"gd_p_{a}")
        st.markdown("##### Grad-CAM (bagian foto yang paling memengaruhi keputusan)")
        names = ui.cnames(b)
        choice = st.selectbox("Jelaskan untuk kelas", ["Kelas yang diprediksi model"] + names, key="gd_target")
        tgt = -1 if choice.startswith("Kelas yang") else names.index(choice)
        cols = st.columns(len(use) + 1)
        small = ui.resize_for_model(img, b["img_size"])
        cols[0].image(small, caption="foto (ukuran masuk model)", width="stretch")
        mt = ui.mtime(path)
        for col, a in zip(cols[1:], use):
            ov, idx, pr = ui.cam_path(path, mt, a, tgt, b["stamp"])
            col.image(ov, caption=f"{ARCH_LABEL.get(a, a)}: menjelaskan {ui.cname(b, idx)} ({pr[idx] * 100:.0f}%)", width="stretch")
        st.caption("Merah/kuning = bagian yang paling berpengaruh, biru = kurang berpengaruh. "
                   "Kalau panas terpusat di latar (lantai, alas, tangan), model mungkin belajar jalan pintas, bukan ciri kotorannya.")


def render() -> None:
    ui.hero("🖼️ Galeri Dataset", "Telusuri semua foto, saring per kelas atau per bagian data, lihat mana yang diprediksi salah, dan buka detailnya.")
    b = ui.require()
    if b is None:
        return
    df = ui.dataset(b)
    if not ui.need_data(df):
        return

    test_rows, test_tail = _test_lookup(b)

    # ------------------------------------------------------------------ filter
    f = st.columns([2.2, 2.2, 1.4, 1.1, 1.1])
    cls_all = sorted(df["class_display"].unique())
    sel_cls = f[0].multiselect("Kelas", cls_all, default=cls_all, key="gal_cls", on_change=_reset_page)
    sel_split = f[1].multiselect("Bagian data", [ui.SPLIT_LABEL[s] for s in SPLIT_ORDER],
                                 default=[ui.SPLIT_LABEL[s] for s in SPLIT_ORDER], key="gal_split", on_change=_reset_page,
                                 help="Latih/Validasi/Uji sesuai pembagian saat pelatihan di Colab. Hanya foto 'Uji' yang mencerminkan kinerja sebenarnya.")
    page_size = f[2].selectbox("Foto per halaman", [12, 24, 48], index=1, key="gal_ps", on_change=_reset_page)
    ncols = f[3].selectbox("Kolom", [3, 4, 6], index=1, key="gal_nc")
    shuffle = f[4].toggle("Acak urutan", value=False, key="gal_shuf", on_change=_reset_page)

    g = st.columns([2.4, 2.4, 2])
    only_wrong = g[0].checkbox("Hanya yang salah diprediksi (foto uji)", key="gal_wrong", on_change=_reset_page,
                               disabled=not test_rows, help="Memakai prediksi data uji yang disimpan dari Colab: foto yang salah di minimal satu model.")
    live = g[1].checkbox("Prediksi langsung (foto non-uji)", key="gal_live",
                         help="Menjalankan kedua model pada foto di halaman ini yang bukan foto uji. Hasil untuk foto latih/validasi optimis.")
    if shuffle:
        g[2].button("🔀 Acak ulang", on_click=lambda: st.session_state.__setitem__("gal_seed", st.session_state.get("gal_seed", 0) + 1))

    inv = {v: k for k, v in ui.SPLIT_LABEL.items()}
    view = df[df["class_display"].isin(sel_cls) & df["split"].isin([inv[s] for s in sel_split])].copy()

    if only_wrong:
        keep = []
        for r in view.itertuples():
            rr = test_rows.get(r.key) or test_tail.get((canon(r.cls), r.fname))
            if rr is not None and any(rr[f"{a}_pred"] != rr["true"] for a in ui.archs(b)):
                keep.append(r.Index)
        view = view.loc[keep]

    if shuffle:
        view = view.sample(frac=1.0, random_state=st.session_state.get("gal_seed", 0))
    view = view.reset_index(drop=True)

    n = len(view)
    pages = max(1, math.ceil(n / page_size))
    if st.session_state.get("gal_page", 1) > pages:
        st.session_state["gal_page"] = 1

    # ------------------------------------------------------------------ ringkasan
    sm = st.columns(len(cls_all) + 1)
    sm[0].metric("Cocok filter", f"{n:,}".replace(",", ".") + f" / {len(df):,}".replace(",", "."))
    vc = view["class_display"].value_counts()
    for col, c in zip(sm[1:], cls_all):
        col.metric(c, int(vc.get(c, 0)))

    if n == 0:
        st.info("Tidak ada foto yang cocok dengan filter. Longgarkan filter di atas.")
        return

    # ------------------------------------------------------------------ detail (di atas grid)
    if st.session_state.get("gal_detail"):
        _detail_panel(b, df, st.session_state["gal_detail"])

    nav = st.columns([1, 1.2, 4])
    page = nav[0].number_input("Halaman", min_value=1, max_value=pages, step=1, key="gal_page")
    nav[1].markdown(f"<div style='padding-top:2rem'>dari <b>{pages}</b> halaman</div>", unsafe_allow_html=True)
    start = (page - 1) * page_size
    chunk = view.iloc[start:start + page_size]

    # ------------------------------------------------------------------ prediksi untuk badge
    use = ui.archs(b)
    preds: dict[str, dict[str, tuple[int, float]]] = {}  # path -> {arch: (idx, conf)}
    csv_paths = set()
    need_live = []
    for r in chunk.itertuples():
        rr = test_rows.get(r.key) or test_tail.get((canon(r.cls), r.fname))
        if rr is not None and r.split == "test":
            d = {}
            for a in use:
                cls_pred = rr[f"{a}_pred"]
                d[a] = (b["classes"].index(cls_pred) if cls_pred in b["classes"] else -1, float(rr[f"{a}_conf"]))
            preds[r.path] = d
            csv_paths.add(r.path)
        else:
            need_live.append(r.path)
    if live and need_live:
        prog = st.progress(0.0, text="Memprediksi...")
        res = ui.predict_many(b, need_live, use, progress=prog)
        prog.empty()
        for i, p in enumerate(need_live):
            preds[p] = {a: (int(np.argmax(res[a][i])), float(np.max(res[a][i]))) for a in use}

    # ------------------------------------------------------------------ grid
    st.caption(f"Foto {start + 1}–{min(start + page_size, n)} dari {n} (pratinjau dipotong persegi; foto utuh ada di Detail). Badge hijau/merah = benar/salah menurut label folder."
               + (" Foto uji memakai prediksi dari Colab." if csv_paths else ""))
    rows = [chunk.iloc[i:i + ncols] for i in range(0, len(chunk), ncols)]
    for ri, rw in enumerate(rows):
        cols = st.columns(ncols)
        for ci, r in enumerate(rw.itertuples()):
            with cols[ci]:
                st.image(ui.thumb(r.path, ui.mtime(r.path)), width="stretch")
                tag = ui.badge(r.class_display, "neutral") + ui.badge(ui.SPLIT_LABEL.get(r.split, "-"), "neutral")
                bd = _badges(preds[r.path], r.true_idx, r.split) if r.path in preds else ui.badge("belum diprediksi", "neutral")
                st.markdown(f'<div class="cap">{tag}<br><span title="{html.escape(r.rel)}">{html.escape(r.fname)}</span><br>{bd}</div>', unsafe_allow_html=True)
                st.button("🔍 Detail", key=f"gd_{start}_{ri}_{ci}", on_click=_open_detail, args=(r.path,), width="stretch")

    if st.session_state.get("gal_detail") is None:
        st.caption("Klik **Detail** pada sebuah foto untuk melihat probabilitas dan Grad-CAM kedua model.")
