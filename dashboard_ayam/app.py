"""Titik masuk dashboard. Jalankan:   .venv\\Scripts\\python.exe -m streamlit run app.py"""
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # supaya "from ayam import ..." selalu ketemu

import streamlit as st  # noqa: E402

from ayam import config, page_eval, page_gallery, page_gradcam, page_home, page_predict, ui  # noqa: E402

st.set_page_config(page_title="Penyakit Ayam: MobileNetV2 vs EfficientNetB0", page_icon="🐔", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

PAGES = {
    "Beranda": page_home.render,
    "Galeri dataset": page_gallery.render,
    "Prediksi foto": page_predict.render,
    "Grad-CAM": page_gradcam.render,
    "Evaluasi": page_eval.render,
}
_DEEP = {"beranda": "Beranda", "galeri": "Galeri dataset", "prediksi": "Prediksi foto", "gradcam": "Grad-CAM", "evaluasi": "Evaluasi"}
if "nav" not in st.session_state:  # tautan langsung, mis. http://localhost:8501/?page=galeri
    st.session_state["nav"] = _DEEP.get(str(st.query_params.get("page", "")).lower(), "Beranda")

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-mark">🐓</span>'
        '<span><strong>Kesehatan Ayam</strong><small>PUSAT DATA UNGGAS</small></span></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Menu", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="sidebar-section-label">PENGATURAN DATA</div>', unsafe_allow_html=True)
    ui.sidebar_data_controls()
    miss = ui.missing_files()
    status_class = "ready" if not miss else "incomplete"
    status_text = "Model siap" if not miss else f"Hasil latih belum lengkap · {len(miss)} berkas"
    st.markdown(
        f'<div class="sidebar-status {status_class}"><span></span>{status_text}</div>'
        f'<div class="sidebar-path"><small>LOKASI MODEL</small><code>{escape(str(config.MODELS_DIR))}</code></div>',
        unsafe_allow_html=True,
    )

PAGES[page]()
