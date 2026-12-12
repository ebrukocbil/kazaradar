import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import store, ui
from src import config

ui.hero("Veri Seti ve Ön İşleme",
        "Modelin kalitesi, verinin kalitesiyle sınırlıdır. Bu sayfada veri setini tanıyor, "
        "<b>veri sızıntısını</b> nasıl tespit edip önlediğimizi ve ön işleme adımlarını anlatıyoruz.",
        eyebrow="Rubrik 1 · Veri seti ve ön işleme")

ds = store.data_summary()
idx = store.dataset_index()

ui.section("Kullanılan veri setleri", kicker="Kaynak")
c1, c2 = st.columns(2)
with c1:
    ui.card("Eğitim verisi: Kaggle CCTV Kaza Veri Seti",
            "<b>Accident Detection From CCTV Footage</b> (Kaggle). Trafik kameralarından ve olay videolarından alınmış, "
            "<b>Accident</b> / <b>Non Accident</b> olarak etiketlenmiş görüntüler. Model bu veriyle eğitilip test edildi.", "🗂️")
with c2:
    ui.card("Dış test verisi: ACCIDENT (gerçek CCTV videoları)",
            "Yaklaşık 2.000 gerçek trafik kamerası kaza videosu; her videoda kazanın olduğu kare etiketli. "
            "Model bu veriyi <b>eğitimde hiç görmedi</b>; gerçek dünyadaki başarısını ölçmek için kullanıldı.", "🌍")

if not ds:
    st.write("")
    ui.empty_state("Veri seti istatistikleri henüz oluşturulmadı.")
    st.stop()

ui.section("Genel istatistikler", kicker="Keşifsel veri analizi (EDA)")
cc = ds["class_counts"]
ui.metric_row([
    ("Ham görüntü", str(ds["n_images_raw"]), "indirilen veri"),
    ("Bozuk / okunamayan", str(ds["n_unreadable"]), "ayıklandı"),
    ("Karışık etiketli sahne", str(ds["duplicates"]["groups_with_conflicting_labels"]), "aynı kamera, kaza öncesi + sonrası"),
    ("Son veri seti", str(ds["n_images_final"]), f"dengesizlik oranı {ds['imbalance_ratio']:.2f}"),
])

if ds.get("source_counts") and len(ds["source_counts"]) > 1:
    names = {"kaggle": "Kaggle CCTV görüntüleri", "accident": "ACCIDENT video kareleri"}
    cols = st.columns(len(ds["source_counts"]) + 1)
    for col, (src, cnt) in zip(cols, ds["source_counts"].items()):
        with col:
            ui.metric(names.get(src, src), str(sum(cnt.values())),
                      f"{cnt.get('Kaza Var', 0)} kaza · {cnt.get('Kaza Yok', 0)} normal")
    with cols[-1]:
        ui.metric("Bağımsız sahne / grup", str(ds.get("n_groups_total", "—")), "Kaggle'da yalnızca ~185 sahne vardı")
    ui.callout("Kaggle veri seti tek başına çok az farklı sahne içerdiği için model görmediği kameralara genelleyemedi "
               "(1. deney). Bu yüzden elimizdeki ACCIDENT videolarından <b>kazadan önceki ve sonraki kareleri</b> çıkararak "
               "eğitim verisine ekledik. Her videonun kareleri tek bir grupta tutulur; aynı video asla hem eğitimde hem testte olmaz.", "ok")

if idx is not None:
    c1, c2 = st.columns(2)
    with c1:
        counts = idx["class_name"].value_counts().reindex(config.CLASS_NAMES).fillna(0).reset_index()
        counts.columns = ["Sınıf", "Görüntü"]
        fig = px.bar(counts, x="Sınıf", y="Görüntü", color="Sınıf", color_discrete_map=ui.CLASS_COLORS, text="Görüntü")
        fig.update_traces(textposition="outside")
        st.plotly_chart(ui.plotly_layout(fig, 340, "Sınıf dağılımı"), use_container_width=True)
    with c2:
        fig = px.histogram(idx, x="brightness", color="class_name", nbins=35, barmode="overlay", opacity=0.65,
                           color_discrete_map=ui.CLASS_COLORS, labels={"brightness": "Ortalama parlaklık (0-255)",
                                                                        "class_name": "Sınıf"})
        st.plotly_chart(ui.plotly_layout(fig, 340, "Parlaklık dağılımı (gece / gündüz çeşitliliği)"), use_container_width=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.scatter(idx, x="width", y="height", color="class_name", opacity=0.55,
                         color_discrete_map=ui.CLASS_COLORS,
                         labels={"width": "Genişlik (px)", "height": "Yükseklik (px)", "class_name": "Sınıf"})
        st.plotly_chart(ui.plotly_layout(fig, 340, "Görüntü çözünürlükleri"), use_container_width=True)
    with c2:
        st.write("")
        ui.callout(f"Görüntüler farklı çözünürlüklerde (medyan <b>{ds['image_size']['median_width']:.0f}×"
                   f"{ds['image_size']['median_height']:.0f}</b> piksel). CNN'ler sabit boyutlu girdi beklediği için "
                   f"tümü <b>{ds['model_input_size']}×{ds['model_input_size']}</b> piksele getirilir.")
        ui.callout("Parlaklık dağılımının geniş olması veri setinde hem <b>gece</b> hem <b>gündüz</b> görüntüleri "
                   "olduğunu gösterir; bu, modelin farklı ışık koşullarına dayanıklı olması için önemlidir.", "ok")

samples = ds.get("samples", [])
if samples:
    ui.section("Örnek görüntüler", kicker="Veriyi tanıyalım")
    for cls in config.CLASS_NAMES:
        files = [s["file"] for s in samples if s["class_name"] == cls][:6]
        if not files:
            continue
        st.markdown(ui.badge(cls, "var" if cls == "Kaza Var" else "yok"), unsafe_allow_html=True)
        cols = st.columns(len(files))
        for col, f in zip(cols, files):
            p = config.DATA_ARTIFACTS_DIR / "samples" / f
            if p.exists():
                col.image(str(p), use_container_width=True)

ui.section("Veri sızıntısı analizi", kicker="En kritik adım")
st.markdown("""
CCTV veri setlerinde aynı videodan arka arkaya alınmış, **neredeyse birbirinin aynısı** kareler bulunur.
Bu kareler hem eğitim hem test bölümüne düşerse model test görüntüsünün ikizini eğitimde görmüş olur ve
başarı **yapay olarak** yüksek çıkar. Literatürde bu veri seti için tam olarak bu sorun raporlanmıştır.

Bazı gruplarda hem **kaza öncesi** hem **kaza sonrası** kareler bulunur (aynı kamera, aynı sahne). Bunlar etiket hatası değildir; modelin "aynı yolda kaza var mı yok mu" ayrımını öğrenmesi için en değerli örneklerdir. Bu yüzden atılmadı, yalnızca aynı bölümde tutuldu.
""")
dup, leak = ds["duplicates"], ds["leakage_original_split"]
ui.metric_row([
    ("Benzer görüntü grubu", str(dup["groups_with_duplicates"]), f"{dup['images_in_duplicate_groups']} görüntü içeriyor"),
    ("En büyük grup", str(dup["largest_group"]), "neredeyse aynı kare"),
    ("Orijinal test sızıntısı", ui.pct(leak.get("test", {}).get("leaked_ratio")),
     f"{leak.get('test', {}).get('leaked_images', '—')} test görüntüsünün eğitimde ikizi var"),
    ("Bizim bölmemizde sızıntı", "%0", "gruplar asla bölünmez"),
])

c1, c2 = st.columns([2, 3])
with c1:
    ui.learn_more("Algısal özet (pHash) nasıl çalışır?", f"""
1. Görüntü **32×32 gri** tonlamaya küçültülür (renk ve boyut farkları önemsizleşir).
2. **Ayrık Kosinüs Dönüşümü (DCT)** alınır; görüntünün frekans bileşenleri çıkarılır.
3. En düşük frekanslı **8×8 = 64 katsayı** medyanla karşılaştırılır → 64 bitlik parmak izi.
4. İki görüntünün parmak izleri arasındaki **Hamming mesafesi** (farklı bit sayısı)
   ≤ **{ds['hash_threshold']}** ise görüntüler "neredeyse aynı" kabul edilir.
5. Benzer görüntüler **birleşim-bul (union-find)** algoritmasıyla gruplanır.

Sıkıştırma, küçük parlaklık farkı veya yeniden boyutlandırma parmak izini çok az değiştirir;
bu yüzden dosya karşılaştırmasının yakalayamadığı tekrarları bulur.
""")
with c2:
    p = store.figure("eda_duplicates.png")
    if p:
        st.image(str(p), caption="Her satır, birbirinin neredeyse aynısı olan bir görüntü grubunu gösterir.")

ui.section("Grup korumalı bölme", kicker="Train / Validation / Test")
sc = ds["split_counts"]
rows = [{"Bölüm": {"train": "Eğitim", "val": "Doğrulama", "test": "Test"}[k], "Sınıf": cls, "Görüntü": v}
        for k in ("train", "val", "test") if k in sc for cls, v in sc[k].items()]
c1, c2 = st.columns([3, 2])
with c1:
    fig = px.bar(pd.DataFrame(rows), x="Bölüm", y="Görüntü", color="Sınıf", text="Görüntü",
                 color_discrete_map=ui.CLASS_COLORS)
    st.plotly_chart(ui.plotly_layout(fig, 340, "%70 eğitim · %15 doğrulama · %15 test"), use_container_width=True)
with c2:
    st.markdown("""
- **Eğitim seti:** model ağırlıklarını öğrenir.
- **Doğrulama seti:** hiperparametre seçimi, erken durdurma ve karar eşiği için kullanılır.
- **Test seti:** yalnızca en sonda, **bir kez** performansı raporlamak için kullanılır.

`StratifiedGroupKFold` ile her bölümde **sınıf oranı korunur** ve aynı gruptaki görüntüler
**asla iki farklı bölüme düşmez**.
""")

ui.section("Ön işleme ve veri artırma", kicker="Pipeline")
ui.pipeline([
    ("Okuma", "RGB'ye çevirme, bozuk dosya kontrolü"),
    ("Boyutlandırma", f"{config.IMG_SIZE}×{config.IMG_SIZE} piksel"),
    ("Tensöre çevirme", "Piksel değerleri 0–1 aralığına"),
    ("Normalizasyon", "ImageNet ortalama ve standart sapması"),
    ("Veri artırma", "Yalnızca eğitimde, her epoch farklı"),
])
p = store.figure("augmentation_examples.png")
if p:
    st.image(str(p), use_container_width=True)
c1, c2 = st.columns(2)
with c1:
    st.markdown("""
| Artırma | Ayar | Neyi taklit eder? |
|---|---|---|
| Rastgele kırpma-ölçekleme | %75–100 alan | Farklı kamera yakınlığı |
| Yatay çevirme | %50 olasılık | Trafiğin iki yönü |
| Döndürme | ±8° | Kamera açısı farkı |
| Renk oynaması | parlaklık/kontrast ±%30 | Gece-gündüz, hava durumu |
| Bulanıklaştırma | %20 olasılık | Düşük kaliteli kamera |
| Rastgele silme | %15 olasılık | Kısmi engellenme (occlusion) |
""")
with c2:
    ui.learn_more("Neden ImageNet normalizasyonu?", """
Transfer learning ile kullandığımız ResNet-50 ve EfficientNet-B0, **ImageNet** veri setinde
(1,2 milyon görüntü, 1000 sınıf) önceden eğitildi. Bu modeller girdilerin her renk kanalında
ortalama **(0.485, 0.456, 0.406)** ve standart sapma **(0.229, 0.224, 0.225)** ile normalize
edilmesini bekler. Aynı normalizasyonu kullanmak, önceden öğrenilmiş özelliklerin doğru çalışmasını sağlar.
""")
    ui.learn_more("Veri artırma neden aşırı öğrenmeyi azaltır?", """
Küçük veri setlerinde model eğitim görüntülerini **ezberleyebilir**. Veri artırma her epoch'ta
görüntünün biraz farklı bir halini gösterir; model piksellerin tam yerini ezberleyemez ve
"çarpışmış araç", "dağılmış parçalar" gibi **genel görsel ipuçlarını** öğrenmek zorunda kalır.
Artırma yalnızca eğitim setine uygulanır; doğrulama ve test görüntüleri değiştirilmez.
""")
