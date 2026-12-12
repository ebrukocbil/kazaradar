import json

import streamlit as st

from components import store, ui
from src import config

ui.hero("Hakkında ve Rapor", "Proje ekibi, değerlendirme ölçütlerinin nasıl karşılandığı, kullanılan teknolojiler ve kaynaklar.",
        eyebrow="Proje bilgisi")

ui.section("Değerlendirme ölçütleri nasıl karşılandı?", kicker="Rubrik eşleştirmesi")
st.markdown("""
| # | Ölçüt | Puan | Projede karşılığı | Sayfa |
|---|---|---|---|---|
| 1 | Veri seti ve ön işleme | 10 | EDA, bozuk dosya ayıklama, **pHash ile veri sızıntısı tespiti**, grup korumalı stratified bölme, normalizasyon, veri artırma | Veri Seti |
| 2 | Model mimarisi ve yöntem seçimi | 15 | CNN seçiminin gerekçesi; sıfırdan CNN vs. ResNet-50 vs. EfficientNet-B0; iki aşamalı transfer learning | Model Mimarileri |
| 3 | Eğitim, hiperparametre ve aşırı öğrenme kontrolü | 15 | Öğrenme eğrileri, ızgara araması, erken durdurma, dropout, weight decay, label smoothing, LR planlaması, **düzenlileştirmesiz karşılaştırma deneyi** | Eğitim Süreci |
| 4 | Performans metrikleri ve yorum | 10 | Accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, MCC, confusion matrix, eşik analizi, hata analizi, **gerçek dünya testi** | Performans, Gerçek Dünya Testi |
| 5 | Açıklanabilirlik (XAI) | 5 | **Grad-CAM** + **Occlusion Sensitivity**, modeller arası karşılaştırma, canlı açıklama | Açıklanabilirlik |
| 6 | Kod, arayüz ve PDF rapor | 5 | Modüler Python kodu, Colab notebook, 10 sayfalı Streamlit uygulaması, PDF rapor | Tüm uygulama |
""")

ui.section("Proje ekibi", kicker="Ekip")
c1, c2, c3 = st.columns(3)
team = [("Üye 1", "Veri seti, ön işleme ve veri sızıntısı analizi"),
        ("Üye 2", "Model mimarileri, eğitim ve hiperparametre araması"),
        ("Üye 3", "Değerlendirme, açıklanabilirlik (XAI) ve Streamlit arayüzü")]
for col, (name, role) in zip((c1, c2, c3), team):
    with col:
        ui.card(name, role, "👤")
st.caption("İsimler ve görev dağılımı app/views/about.py dosyasından düzenlenebilir.")

ui.section("Teknolojiler", kicker="Kullanılan araçlar")
st.markdown("""
| Alan | Araç |
|---|---|
| Derin öğrenme | PyTorch, torchvision (ResNet-50, EfficientNet-B0 ön eğitimli ağırlıkları) |
| Veri işleme | NumPy, pandas, OpenCV, Pillow, scikit-learn |
| Eğitim ortamı | Google Colab (NVIDIA T4 GPU), kagglehub |
| Görselleştirme | Plotly, Matplotlib |
| Arayüz | Streamlit |
""")

ui.section("Sınırlamalar ve gelecek çalışmalar", kicker="Dürüst değerlendirme")
c1, c2 = st.columns(2)
with c1:
    st.markdown("""
**Sınırlamalar**
- Model tek kareye bakar; kazanın **zamansal** gelişimini (araçların hareketini) doğrudan modellemez.
- Eğitim verisi görece küçüktür ve kaynak çeşitliliği sınırlıdır.
- Gerçek dünya testinde görülen **alan kayması**, farklı kameralarda performansın düşebileceğini gösterir.
""")
with c2:
    st.markdown("""
**Gelecek çalışmalar**
- Kare dizilerini birlikte işleyen **CNN + LSTM** veya **3D CNN / Video Transformer** modelleri
- YOLO ile araç tespiti + takip (tracking) bilgisinin modele eklenmesi
- Hedef kameralardan az sayıda etiketli örnekle **alan uyarlaması** (domain adaptation)
- Gerçek zamanlı kamera akışı ve otomatik acil durum bildirimi
""")

ui.section("Kaynaklar", kicker="Referanslar")
st.markdown("""
1. Kaggle — *Accident Detection From CCTV Footage* veri seti (`ckay16/accident-detection-from-cctv-footage`).
2. Picek, L. vd. (2026). *ACCIDENT: A Benchmark Dataset for Vehicle Accident Detection from Traffic Surveillance Videos.* CVPR Workshops.
3. He, K. vd. (2016). *Deep Residual Learning for Image Recognition.* CVPR. (ResNet)
4. Tan, M. ve Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
5. Selvaraju, R. R. vd. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
6. Zeiler, M. D. ve Fergus, R. (2014). *Visualizing and Understanding Convolutional Networks.* ECCV. (Occlusion sensitivity)
7. Loshchilov, I. ve Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR. (AdamW)
8. World Health Organization (2023). *Global Status Report on Road Safety 2023.*
""")

ui.section("Rapor ve çıktılar", kicker="İndir")
c1, c2 = st.columns(2)
report = config.PROJECT_ROOT / "docs" / "rapor.pdf"
with c1:
    if report.exists():
        st.download_button("📄 PDF raporu indir", report.read_bytes(), file_name="KazaRadar_Rapor.pdf", mime="application/pdf",
                           type="primary", use_container_width=True)
    else:
        ui.empty_state("PDF rapor henüz eklenmedi.", "Hazırlandığında <code>docs/rapor.pdf</code> olarak kaydedin.")
with c2:
    s = store.summary()
    if s:
        st.download_button("📊 Sonuç özetini indir (JSON)", json.dumps(s, indent=2, ensure_ascii=False),
                           file_name="kazaradar_ozet.json", mime="application/json", use_container_width=True)
