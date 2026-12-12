import streamlit as st

from components import store, ui
from src import config

ui.hero("Model Mimarileri",
        "Üç farklı yaklaşımı karşılaştırdık: sıfırdan tasarlanmış bir CNN ve ImageNet'te önceden eğitilmiş "
        "iki güçlü mimari. Bu sayfada her modelin yapısını ve neden seçildiğini anlatıyoruz.",
        eyebrow="Rubrik 2 · Model mimarisi ve yöntem seçimi")

ui.section("Neden evrişimli sinir ağı (CNN)?", kicker="Yöntem seçimi")
st.markdown("""
Verimiz **görüntü** olduğu için en uygun yöntem evrişimli sinir ağlarıdır (CNN). Klasik tam bağlantılı
ağların aksine CNN'ler:
- **Yerel desenleri** (kenar, köşe, doku) küçük filtrelerle yakalar ve bunları katman katman birleştirerek
  karmaşık nesneleri (araç, hasar, enkaz) tanır,
- **Ağırlık paylaşımı** sayesinde çok daha az parametreyle çalışır,
- Nesnenin görüntünün neresinde olduğundan büyük ölçüde bağımsız (**öteleme değişmezliği**) öğrenir.
""")

ui.learn_more("CNN'in temel yapı taşları", """
| Katman | Görevi |
|---|---|
| **Evrişim (Convolution)** | Küçük bir filtre (ör. 3×3) görüntü üzerinde kaydırılır; her konumda çarpım-toplam alınarak *özellik haritası* üretilir. Filtre ağırlıkları eğitimde öğrenilir. |
| **Aktivasyon (ReLU)** | `ReLU(x) = max(0, x)`. Ağa doğrusal olmayanlık katar; aksi halde katmanlar ne kadar çok olursa olsun tek bir doğrusal dönüşüme indirgenirdi. Sigmoid'e göre *kaybolan gradyan* sorununu azaltır. |
| **Batch Normalization** | Her katmanın çıktısını mini-batch içinde normalize eder; eğitimi hızlandırır ve kararlı hale getirir. |
| **Havuzlama (Max Pooling)** | Özellik haritasını küçültür (ör. 2×2 bölgeden en büyük değer); hesaplamayı azaltır, küçük kaymalara dayanıklılık kazandırır. |
| **Global Average Pooling** | Her özellik haritasının ortalamasını alarak sabit uzunlukta bir vektör üretir. |
| **Dropout** | Eğitimde nöronların rastgele bir kısmını kapatır; ağın tek bir nörona aşırı bağımlı olmasını engeller. |
| **Tam bağlantılı + Softmax** | Son katman 2 sayı (logit) üretir; softmax bunları toplamı 1 olan olasılıklara çevirir: `p_i = e^{z_i} / Σ e^{z_j}` |
""")
ui.learn_more("Eğitim nasıl gerçekleşir? (Kayıp fonksiyonu, geri yayılım, optimizasyon)", """
1. **İleri yayılım (forward pass):** görüntü ağdan geçer, softmax olasılıkları elde edilir.
2. **Kayıp (loss):** *Çapraz entropi* (cross-entropy) kullandık: `L = −Σ y_i · log(p_i)`.
   Doğru sınıfa düşük olasılık verildiğinde kayıp büyür. *Label smoothing (0.1)* ile hedef etiketler
   %100 yerine %95'e yumuşatılır; model aşırı emin olmaz.
3. **Geri yayılım (backpropagation):** zincir kuralıyla kaybın **her ağırlığa göre gradyanı** (∂L/∂w)
   son katmandan ilk katmana doğru hesaplanır.
4. **Optimizasyon:** *AdamW* optimizer ağırlıkları gradyanın tersi yönünde günceller:
   `w ← w − η · (uyarlanmış gradyan) − η · λ · w`. Burada η öğrenme oranı, λ weight decay katsayısıdır.
   Adam her parametre için öğrenme oranını gradyanın geçmiş ortalamalarına göre uyarlar.
5. Bu döngü tüm eğitim verisi için tekrarlanır = **1 epoch**.
""")
ui.learn_more("Transfer learning nedir, neden kullandık?", """
Sıfırdan bir derin ağı eğitmek **milyonlarca** etiketli görüntü ister; bizim veri setimiz ise birkaç bin görüntü.
**Transfer learning**'de ImageNet'te (1,2 milyon görüntü) eğitilmiş bir ağın öğrendiği genel görsel
özellikler (kenarlar, dokular, nesne parçaları, araçlar) alınıp kendi problemimize uyarlanır.

**İki aşamalı ince ayar (fine-tuning) uyguladık:**
1. **Aşama 1 (ilk 3 epoch):** gövde (backbone) **dondurulur**, yalnızca yeni eklenen sınıflandırıcı katman
   yüksek öğrenme oranıyla eğitilir. Rastgele başlatılmış katmanın büyük gradyanları önceden öğrenilmiş
   ağırlıkları bozmaz.
2. **Aşama 2:** tüm ağ açılır ve **küçük öğrenme oranıyla** ince ayar yapılır; özellikler kaza görüntülerine uyarlanır.
""")

ui.section("Karşılaştırılan modeller", kicker="Mimariler")
s = store.summary()
info = {
    "simple_cnn": ("🧱", "Sıfırdan tasarladığımız referans model",
                   "4 evrişim bloğu (her blokta 2× [Conv 3×3 → BatchNorm → ReLU] + MaxPool), kanal sayısı "
                   "32 → 64 → 128 → 256. Ardından Global Average Pooling, Dropout ve 2 tam bağlantılı katman.",
                   "Transfer learning'in katkısını ölçmek için <b>referans (baseline)</b>. Bütün katmanları "
                   "bizim tasarımımız; ağın her parçası açıklanabilir.",
                   "ImageNet ön eğitimi yok, rastgele başlatma"),
    "resnet50": ("🏛️", "ImageNet ön eğitimli, 50 katmanlı artık ağ",
                 "Artık (residual) bloklar: her blokta girdi, blok çıktısına doğrudan eklenir (<code>y = F(x) + x</code>). "
                 "Bu <b>kısayol bağlantıları</b> sayesinde gradyan derin katmanlara kaybolmadan ulaşır ve 50 katman eğitilebilir.",
                 "Bilgisayarlı görüde en yaygın kullanılan güçlü referans mimarilerden biri.",
                 "ImageNet1K_V2 ağırlıkları, iki aşamalı ince ayar"),
    "efficientnet_b0": ("⚡", "ImageNet ön eğitimli, verimli ölçeklenmiş ağ",
                        "MBConv blokları (ters artık bloklar + derinlemesine ayrılabilir evrişim) ve "
                        "<b>Squeeze-and-Excitation</b> kanal dikkati. Derinlik, genişlik ve çözünürlük birlikte, "
                        "dengeli (compound scaling) ölçeklenir.",
                        "Çok az parametreyle yüksek doğruluk → CPU'da hızlı, <b>gerçek zamanlı kamera</b> analizine uygun.",
                        "ImageNet1K_V1 ağırlıkları, iki aşamalı ince ayar"),
}
cols = st.columns(3)
for col, name in zip(cols, config.MODEL_NAMES):
    icon, sub, arch, why, init = info[name]
    m = (s or {}).get("models", {}).get(name)
    extra = ""
    if m:
        b1 = ui.badge("{:.1f} M parametre".format(m["params_m"]))
        b2 = ui.badge("CPU: {:.0f} ms".format(m["latency_ms_cpu"]))
        b3 = ui.badge("Test F1: " + ui.pct(m["test_f1"]), "yok")
        extra = f"<br><br>{b1} {b2} {b3}"
    with col:
        ui.card(config.MODEL_DISPLAY_NAMES[name],
                f"<i>{sub}</i><br><br><b>Mimari:</b> {arch}<br><br><b>Neden?</b> {why}<br><br>"
                f"<b>Başlatma:</b> {init}{extra}", icon)

ui.section("Basit CNN katman katman", kicker="Kendi tasarımımız")
st.markdown("""
| # | Katman | Çıktı boyutu |
|---|---|---|
| 0 | Girdi (RGB görüntü) | 3 × 224 × 224 |
| 1 | Blok 1: 2×(Conv3×3 → BN → ReLU) → MaxPool | 32 × 112 × 112 |
| 2 | Blok 2 | 64 × 56 × 56 |
| 3 | Blok 3 | 128 × 28 × 28 |
| 4 | Blok 4 (**Grad-CAM bu katmandan alınır**) | 256 × 14 × 14 |
| 5 | Global Average Pooling | 256 |
| 6 | Dropout(0.5) → Linear(256→128) → ReLU → Dropout(0.25) | 128 |
| 7 | Linear(128→2) → Softmax | 2 (Kaza Yok, Kaza Var) |
""")

ui.section("Eğitim ayarları", kicker="Ortak konfigürasyon")
hp = (s or {}).get("hparam_best", {})
st.markdown(f"""
| Ayar | Değer | Açıklama |
|---|---|---|
| Kayıp fonksiyonu | Cross-Entropy + label smoothing 0.1 | Sınıflandırma için standart kayıp |
| Optimizer | AdamW | Uyarlanabilir öğrenme oranı + doğru uygulanmış weight decay |
| Öğrenme oranı (ince ayar) | {hp.get('lr', 'hiperparametre aramasıyla seçildi')} | Izgara aramasıyla seçildi |
| Dropout | {hp.get('dropout', 'hiperparametre aramasıyla seçildi')} | Izgara aramasıyla seçildi |
| Weight decay | 1e-4 | L2 düzenlileştirme |
| Batch boyutu | 32 | |
| Öğrenme oranı planlaması | ReduceLROnPlateau (×0.5, sabır 2) | Doğrulama kaybı durunca öğrenme oranı yarıya iner |
| Erken durdurma | sabır 6 epoch | En iyi epoch'un ağırlıkları geri yüklenir |
| Karışık hassasiyet (AMP) | GPU'da açık | Daha hızlı eğitim |
""")
