import streamlit as st

from components import store, ui
from src import config

ui.hero(
    config.PROJECT_NAME,
    "Trafik kameralarından (CCTV) gelen görüntülerde <b>kazayı otomatik tespit eden</b>, kararını "
    "<b>ısı haritalarıyla açıklayan</b> ve videoları kare kare analiz edebilen bir derin öğrenme sistemi.",
    eyebrow="Derin Öğrenme Dönem Projesi",
)

s = store.summary()
ds = store.data_summary()

if s:
    best = s["best_model"]
    m = s["models"][best]
    ui.metric_row([
        ("En iyi model", config.MODEL_DISPLAY_NAMES[best].split(" (")[0], "doğrulama ROC-AUC'ye göre seçildi"),
        ("Test dengeli doğruluk", ui.pct(m.get("test_balanced_accuracy", m.get("test_accuracy"))), "iki sınıf eşit ağırlıkta (rastgele = %50)"),
        ("Test ROC-AUC", f"{m['test_roc_auc']:.3f}" if m.get("test_roc_auc") is not None else "—", "eşikten bağımsız ayırt etme gücü"),
        ("CPU çıkarım süresi", f"{m['latency_ms_cpu']:.0f} ms", "tek görüntü, ekran kartı olmadan"),
    ])
else:
    ui.callout("Sonuç kartları, Colab notebook'u çalıştırılıp <code>artifacts</code> klasörü projeye eklendiğinde "
               "otomatik dolacak. Proje açıklamaları aşağıda.", "warn")

ui.section("Problem: Neden otomatik kaza tespiti?", kicker="Motivasyon")
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("Can kaybı çok yüksek", "Dünya Sağlık Örgütü'ne göre trafik kazalarında her yıl yaklaşık <b>1,19 milyon</b> kişi "
            "hayatını kaybediyor, <b>20–50 milyon</b> kişi yaralanıyor (WHO, 2023).", "🚑")
with c2:
    ui.card("Her dakika önemli", "Kazanın erken fark edilmesi ilk yardımın daha hızlı ulaşmasını ve arkadan gelen "
            "araçlarla <b>ikincil kazaların</b> önlenmesini sağlar.", "⏱️")
with c3:
    ui.card("Kameralar var, izleyen yok", "Şehirlerde binlerce trafik kamerası bulunur; hepsini aynı anda "
            "insanların izlemesi mümkün değildir. Yapay zekâ bu yükü üstlenebilir.", "📹")

ui.callout(
    "Bu bir istatistik değil. Türkiye'de, kazası <b>saatlerce kimse tarafından fark edilmediği</b> için "
    "hayatını kaybeden gerçek insanlar var. Aşağıdaki üç olay, haber kaynaklarıyla birlikte belgelenmiştir.",
    "danger",
)

ui.news_card(
    name="Ömer Kocausta (33) — Denizli, Bekilli",
    meta="13 Ekim 2026 · berber",
    text="Bir eğlence mekânından ayrıldıktan sonra kontrolden çıkan aracı dereye uçtu. Kaza, aramadan "
         "bağımsız olarak yaklaşık <b>3 saat sonra</b> yoldan geçen bir vatandaş tarafından tesadüfen fark edildi. "
         "Sağlık ekipleri ulaştığında kan kaybından hayatını kaybetmişti.",
    source_name="Aydın Denge Haber",
    source_url="https://www.aydindenge.com.tr/denizli/13/10/2026/kazadan-saatler-sonra-bulundu-kurtarilamadi",
    photo_url="https://www.aydindenge.com.tr/media/denge/YTZjVgIrnBbMYGZoWjQxoKSPKOgSVMxBEeHqGlcLAngCLImMyjgEfoYJoLQfbWIY.jpg",
)
ui.news_card(
    name="Hüseyin Cahit Soytaş (78) — Adana, Kozan",
    meta="15 Ekim 2022",
    text="Keskin bir virajı alamayan sürücünün aracı şarampole yuvarlanıp dere yatağında gözden kayboldu. "
         "Ailesi kendisinden haber alamayınca jandarmaya başvurdu; güzergâhı ancak kamera kayıtları incelenerek "
         "belirlenebildi. Araç ve sürücü <b>yaklaşık 9 saat sonra</b> bulunabildi.",
    source_name="Mynet",
    source_url="https://www.mynet.com/trafik-kazasi-gecirdi-cesedi-saatler-sonra-bulundu-110107011325",
    photo_url="https://imgrosetta.mynet.com.tr/file/15661404/15661404-860x480.jpg",
)
ui.news_card(
    name="Erencan Fiş (19) — Bolu",
    meta="26 Ocak 2026",
    text="Gece motosikletiyle kontrolünü kaybedip yol kenarındaki refüje savrulan genç sürücü, kimse tarafından "
         "fark edilmeden <b>sabaha kadar</b> olay yerinde kaldı. Kendisine ancak ailesinin telefon konum "
         "uygulamasıyla yaptığı takip sayesinde ulaşılabildi.",
    source_name="Bolu'nun Sesi",
    source_url="https://www.bolununsesi.com/haber/172118/gece-fark-edilmeyen-motosiklet-kazasi-19-yasindaki-genc-olu-bulundu",
    photo_url="https://www.bolununsesi.com/fotolar/2026/gece-fark-edilmeyen-motosiklet-kazasi-19-yasindaki-genc-olu-bulundu-1769415524.jpg",
)
st.caption("Fotoğraflar ilgili haber kaynaklarından alınmıştır; telif hakları kaynak kuruluşlara aittir.")

ui.section("Projenin amacı", kicker="Hedef")
st.markdown("""
Bu projede bir trafik kamerası görüntüsünde **kaza olup olmadığını** sınıflandıran bir derin öğrenme modeli
geliştirdik. Proje dört soruya cevap arıyor:

1. **Veri:** Gerçek CCTV görüntüleriyle güvenilir bir veri seti nasıl hazırlanır? Veri sızıntısı nasıl önlenir?
2. **Model:** Sıfırdan bir CNN mi, yoksa önceden eğitilmiş (transfer learning) bir model mi daha başarılı?
3. **Güvenilirlik:** Model kararını görüntünün **neresine bakarak** veriyor? (Grad-CAM)
4. **Gerçek dünya:** Model hiç görmediği, farklı kaynaktan gelen kamera videolarında nasıl çalışıyor?
""")

ui.section("Sistem nasıl çalışıyor?", kicker="Uçtan uca akış")
ui.pipeline([
    ("Girdi", "CCTV görüntüsü veya videodan alınan kare"),
    ("Ön işleme", "224×224 boyut, ImageNet normalizasyonu"),
    ("CNN", "Evrişim katmanları görsel özellikleri çıkarır"),
    ("Softmax", "Kaza Var / Kaza Yok olasılığı"),
    ("Karar eşiği", "Doğrulama setinde seçilen eşikle karar"),
    ("Açıklama", "Grad-CAM ısı haritası"),
    ("Uyarı", "Videoda kaza anı ve zaman bilgisi"),
])

ui.section("Neler yaptık?", kicker="Katkılar")
c1, c2 = st.columns(2)
with c1:
    ui.card("Veri sızıntısını tespit ettik ve önledik",
            "Algısal özet (pHash) ile <b>neredeyse aynı kareleri</b> bulduk ve bunları gruplayıp aynı bölüme koyduk. "
            "Böylece test başarısı ezberi değil, gerçek genellemeyi ölçüyor.", "🔍")
    st.write("")
    ui.card("Üç farklı modeli karşılaştırdık",
            "Sıfırdan yazdığımız <b>Basit CNN</b>, ImageNet ön eğitimli <b>ResNet-50</b> ve <b>EfficientNet-B0</b>. "
            "Hiperparametre araması ve iki aşamalı ince ayar uyguladık.", "🧠")
    st.write("")
    ui.card("Aşırı öğrenmeyi kontrol altına aldık",
            "Veri artırma, dropout, weight decay, label smoothing ve erken durdurma. Etkisini düzenlileştirmesiz "
            "bir deneyle <b>grafikle kanıtladık</b>.", "🛡️")
with c2:
    ui.card("Kararları açıklanabilir yaptık",
            "<b>Grad-CAM</b> ve <b>Occlusion Sensitivity</b> ile modelin baktığı bölgeleri görselleştirdik; "
            "yanlış tahminleri de inceledik.", "🔥")
    st.write("")
    ui.card("Video analizi ekledik",
            "Videodan belirli aralıklarla kareler alınıp sınıflandırılıyor; olasılık zaman çizelgesi ve "
            "<b>kaza anı tespiti</b> gösteriliyor.", "🎬")
    st.write("")
    ui.card("Gerçek dünya testi yaptık",
            "Modeli eğitimde hiç görmediği <b>ACCIDENT</b> veri setindeki gerçek CCTV videolarında test edip "
            "alan kaymasını (domain shift) ölçtük.", "🌍")

if ds:
    ui.section("Veri seti bir bakışta", kicker="Veri")
    cc = ds["class_counts"]
    ui.metric_row([
        ("Toplam görüntü", f"{ds['n_images_final']:,}".replace(",", "."), "temizlik sonrası"),
        ("Kaza Var", f"{cc.get('Kaza Var', 0)}", "pozitif sınıf"),
        ("Kaza Yok", f"{cc.get('Kaza Yok', 0)}", "negatif sınıf"),
        ("Benzer görüntü grubu", f"{ds['duplicates']['groups_with_duplicates']}", "pHash ile bulundu"),
    ])

st.write("")
ui.callout("👈 Soldaki menüden sırasıyla <b>Veri Seti → Model Mimarileri → Eğitim → Performans → XAI</b> sayfalarını "
           "gezerek projenin tüm aşamalarını görebilir, <b>Canlı Demo</b> bölümünde kendi görüntü ve videolarınızı "
           "test edebilirsiniz.")
