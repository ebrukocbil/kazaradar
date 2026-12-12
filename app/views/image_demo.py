import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from components import store, ui
from src import config

ui.hero("Görüntü Analizi",
        "Bir trafik kamerası görüntüsü yükleyin; model kaza olup olmadığını olasılığıyla birlikte söylesin ve "
        "kararını ısı haritasıyla açıklasın.", eyebrow="Canlı demo")

pred = store.predictor()
if pred is None:
    ui.empty_state("Demo için eğitilmiş model gerekiyor.")
    st.stop()

ds = store.data_summary() or {}
sample_files = [s["file"] for s in ds.get("samples", [])]

left, right = st.columns([2, 3], gap="large")
with left:
    ups = st.file_uploader("Görüntü yükleyin (birden fazla seçebilirsiniz)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                           accept_multiple_files=True)
    choice = st.selectbox("…veya veri setinden bir örnek seçin", ["—"] + sample_files)
    threshold = st.slider("Karar eşiği", 0.05, 0.95, float(pred.threshold), 0.01,
                          help="Kaza olasılığı bu değerin üzerindeyse 'Kaza Var' denir. Varsayılan değer doğrulama setinde dengeli doğruluğu en yüksek yapan eşiktir.")
    show_cam = st.toggle("Grad-CAM ısı haritasını göster", value=True)
    st.caption(f"Kullanılan model: **{config.MODEL_DISPLAY_NAMES[pred.model_name]}** (soldaki menüden değiştirilebilir)")

images = [(u.name, Image.open(u).convert("RGB")) for u in (ups or [])]
if not images and choice != "—":
    images = [(choice, Image.open(config.DATA_ARTIFACTS_DIR / "samples" / choice).convert("RGB"))]

with right:
    if not images:
        ui.empty_state("Bir görüntü yükleyin veya örnek seçin.", "JPG, PNG veya WEBP formatında trafik görüntüleri desteklenir.")
    elif len(images) == 1:
        name, img = images[0]
        r = pred.predict(img, threshold)
        ui.result_box(r.label == 1, r.prob_accident)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=r.prob_accident * 100, number={"suffix": "%"},
                                     gauge={"axis": {"range": [0, 100]},
                                            "bar": {"color": ui.DANGER if r.label else ui.SAFE},
                                            "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": threshold * 100},
                                            "steps": [{"range": [0, threshold * 100], "color": "#ECFDF5"},
                                                      {"range": [threshold * 100, 100], "color": "#FEF2F2"}]},
                                     title={"text": "Kaza olasılığı"}))
        st.plotly_chart(ui.plotly_layout(fig, 250), use_container_width=True)
        cols = st.columns(2 if show_cam else 1)
        cols[0].image(img, caption="Girdi görüntüsü", use_container_width=True)
        if show_cam:
            with st.spinner("Grad-CAM hesaplanıyor..."):
                cols[1].image(pred.gradcam(img)[0], caption="Grad-CAM: modelin baktığı bölgeler", use_container_width=True)

if len(images) > 1:
    ui.section(f"{len(images)} görüntünün toplu analizi", kicker="Sonuçlar")
    ncol = 4
    for i in range(0, len(images), ncol):
        cols = st.columns(ncol)
        for col, (name, img) in zip(cols, images[i:i + ncol]):
            r = pred.predict(img, threshold)
            shown = pred.gradcam(img)[0] if show_cam else np.array(img)
            col.image(shown, use_container_width=True)
            col.markdown(f"{ui.badge(r.class_name, 'var' if r.label else 'yok')} &nbsp; **%{r.prob_accident * 100:.1f}**"
                         f"<br><small>{name}</small>", unsafe_allow_html=True)

ui.learn_more("Model bu kararı nasıl veriyor?", """
1. Görüntü **224×224** boyutuna getirilir ve ImageNet istatistikleriyle normalize edilir.
2. Evrişim katmanları görüntüden katman katman özellik çıkarır: önce kenar ve renkler, sonra dokular,
   en derinde ise "araç", "hasar", "enkaz" gibi anlamlı kavramlar.
3. Son katman iki sayı (logit) üretir; **softmax** bunları olasılığa çevirir.
4. "Kaza Var" olasılığı **karar eşiğini** geçerse görüntü kaza olarak işaretlenir.
5. **Grad-CAM**, son evrişim katmanındaki hangi bölgelerin bu kararı en çok etkilediğini ısı haritası olarak gösterir.
""")
