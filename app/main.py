"""KazaRadar AI — Streamlit uygulaması (giriş noktası).

Çalıştırma (proje klasöründen):
    streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from components import store, ui  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(page_title=config.PROJECT_NAME, page_icon="🚦", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

V = APP_DIR / "views"
pages = {
    "Proje": [
        st.Page(V / "home.py", title="Ana Sayfa", icon=":material/home:", default=True),
        st.Page(V / "dataset.py", title="Veri Seti ve Ön İşleme", icon=":material/dataset:"),
        st.Page(V / "models.py", title="Model Mimarileri", icon=":material/account_tree:"),
    ],
    "Sonuçlar": [
        st.Page(V / "training.py", title="Eğitim Süreci", icon=":material/monitoring:"),
        st.Page(V / "performance.py", title="Performans", icon=":material/leaderboard:"),
        st.Page(V / "xai.py", title="Açıklanabilirlik (XAI)", icon=":material/visibility:"),
    ],
    "Canlı Demo": [
        st.Page(V / "image_demo.py", title="Görüntü Analizi", icon=":material/image_search:"),
        st.Page(V / "video_demo.py", title="Video Analizi", icon=":material/videocam:"),
        st.Page(V / "real_world.py", title="Gerçek Dünya Testi", icon=":material/public:"),
    ],
    "Proje Bilgisi": [
        st.Page(V / "about.py", title="Hakkında ve Rapor", icon=":material/info:"),
    ],
}

with st.sidebar:
    st.markdown(f'<div class="kr-brand"><b>🚦 {config.PROJECT_NAME}</b>'
                f'<span>{config.PROJECT_TAGLINE}</span></div>', unsafe_allow_html=True)

nav = st.navigation(pages)

with st.sidebar:
    models = store.available_models()
    if models:
        current = store.selected_model()
        best = (store.summary() or {}).get("best_model")
        label = lambda m: config.MODEL_DISPLAY_NAMES[m] + ("  ⭐" if m == best else "")  # noqa: E731
        st.session_state["model_key"] = st.selectbox("Demo modeli", models, index=models.index(current),
                                                     format_func=label,
                                                     help="Canlı demo sayfalarında kullanılacak model. ⭐ = doğrulama ROC-AUC'ye göre en iyi model.")
    else:
        st.caption("⚠️ Henüz eğitilmiş model yok. Colab notebook'unu çalıştırıp `artifacts` klasörünü projeye kopyalayın.")
    st.caption("Derin Öğrenme Dönem Projesi · 2026")

nav.run()
