import numpy as np
import streamlit as st
from PIL import Image

from components import store, ui
from src import config

ui.hero("Açıklanabilir Yapay Zekâ (XAI)",
        "Bir modelin %95 doğrulukla çalışması yetmez; <b>doğru sebeple</b> doğru karar verdiğinden emin olmalıyız. "
        "Grad-CAM ve Occlusion Sensitivity ile modelin görüntünün neresine baktığını görselleştiriyoruz.",
        eyebrow="Rubrik 5 · Açıklanabilirlik")

c1, c2 = st.columns(2)
with c1:
    ui.card("Grad-CAM", "Son evrişim katmanının özellik haritalarını, “kaza var” skorunun <b>gradyanlarıyla</b> "
            "ağırlıklandırarak bir ısı haritası üretir. Kırmızı bölgeler kararı en çok etkileyen bölgelerdir. "
            "Tek bir ileri + geri yayılımla hesaplanır, çok hızlıdır.", "🔥")
with c2:
    ui.card("Occlusion Sensitivity", "Görüntünün küçük parçaları sırayla gri bir kareyle <b>kapatılır</b> ve “kaza var” "
            "olasılığının ne kadar düştüğü ölçülür. Modelin içine bakmaz (model-agnostic); Grad-CAM'i "
            "<b>doğrulamak</b> için kullandık.", "🧩")

ui.learn_more("Grad-CAM'in matematiği", r"""
1. Görüntü modelden geçirilir; son evrişim katmanındaki $K$ adet özellik haritası $A^k$ saklanır.
2. Hedef sınıfın skoru $y^c$ ("Kaza Var" logiti) için geri yayılımla gradyanlar hesaplanır: $\dfrac{\partial y^c}{\partial A^k_{ij}}$
3. Her özellik haritasının önem ağırlığı, gradyanların uzamsal ortalamasıdır:
   $$\alpha_k^c = \frac{1}{Z}\sum_i\sum_j \frac{\partial y^c}{\partial A^k_{ij}}$$
4. Isı haritası, ağırlıklı toplamın pozitif kısmıdır:
   $$L^c_{\text{Grad-CAM}} = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big)$$
5. Harita görüntü boyutuna büyütülüp 0–1 aralığına normalize edilir ve görüntünün üzerine bindirilir.

ReLU kullanılmasının sebebi: yalnızca sınıf skorunu **artıran** bölgelerle ilgileniyoruz.
""")

ui.section("Test setinden örnekler", kicker="Eğitim sonrası üretilen galeri")
p = store.figure("xai_gallery.png")
if p:
    st.image(str(p), use_container_width=True)
    ui.callout("Doğru tahminlerde ısı haritasının <b>çarpışan araçlar, enkaz ve hasarlı bölge</b> üzerinde yoğunlaşması "
               "modelin doğru ipuçlarını öğrendiğini gösterir. İki farklı yöntemin (Grad-CAM ve Occlusion) aynı bölgeyi "
               "işaret etmesi açıklamanın güvenilirliğini artırır. Yanlış tahminlerde ise modelin dikkatinin nereye "
               "kaydığı görülür (ör. kalabalık trafik, yol kenarındaki nesneler).", "ok")
else:
    ui.empty_state("XAI galerisi henüz oluşturulmadı.")

p = store.figure("xai_model_comparison.png")
if p:
    ui.section("Modeller nereye bakıyor?", "Aynı kaza görüntülerinde üç modelin Grad-CAM haritaları.", kicker="Karşılaştırma")
    st.image(str(p), use_container_width=True)
    st.caption("Transfer learning modelleri genellikle kaza bölgesine daha odaklı bakar; sıfırdan eğitilen Basit CNN'in "
               "dikkati daha dağınık olabilir. Bu, transfer learning'in neden daha iyi genellediğine görsel bir kanıttır.")

ui.section("Kendiniz deneyin", "Bir görüntü yükleyin veya örneklerden birini seçin; model tahminini ve açıklamasını görün.",
           kicker="Canlı açıklama")
pred = store.predictor()
if pred is None:
    ui.empty_state("Canlı açıklama için eğitilmiş model gerekiyor.")
    st.stop()

ds = store.data_summary() or {}
sample_files = [s["file"] for s in ds.get("samples", [])]
c1, c2 = st.columns([1, 1])
with c1:
    up = st.file_uploader("Görüntü yükleyin", type=["jpg", "jpeg", "png", "webp", "bmp"], key="xai_up")
with c2:
    choice = st.selectbox("…veya bir örnek seçin", ["—"] + sample_files, key="xai_sample")
method = st.radio("Yöntem", ["Grad-CAM", "Occlusion Sensitivity", "İkisi birden"], horizontal=True)

image = None
if up is not None:
    image = Image.open(up).convert("RGB")
elif choice != "—":
    image = Image.open(config.DATA_ARTIFACTS_DIR / "samples" / choice).convert("RGB")

if image is not None:
    with st.spinner("Model inceliyor..."):
        result = pred.predict(image)
        outputs = [("Orijinal", np.array(image))]
        if method in ("Grad-CAM", "İkisi birden"):
            outputs.append(("Grad-CAM", pred.gradcam(image)[0]))
        if method in ("Occlusion Sensitivity", "İkisi birden"):
            outputs.append(("Occlusion", pred.occlusion(image)[0]))
    ui.result_box(result.label == 1, result.prob_accident)
    st.write("")
    cols = st.columns(len(outputs))
    for col, (title, img) in zip(cols, outputs):
        col.image(img, caption=title, use_container_width=True)
    st.caption(f"Model: {config.MODEL_DISPLAY_NAMES[pred.model_name]} · karar eşiği {pred.threshold:.2f} · "
               "ısı haritası her zaman “Kaza Var” sınıfı için hesaplanır.")
