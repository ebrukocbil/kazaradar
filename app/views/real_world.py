import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import store, ui
from src import config

ui.hero("Gerçek Dünya Testi",
        "Test setinde başarılı olmak yetmez: model <b>hiç görmediği, farklı kaynaktan gelen</b> gerçek trafik kamerası "
        "videolarında nasıl çalışıyor? Bu soruyu ACCIDENT veri setiyle cevaplıyoruz.",
        eyebrow="Genelleme · Alan kayması (domain shift)")

ui.section("Deney tasarımı", kicker="Yöntem")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("""
**ACCIDENT** veri setinde yaklaşık 2.000 gerçek CCTV kaza videosu bulunur ve her videoda kazanın gerçekleştiği
kare etiketlenmiştir. Her videodan iki kare alıyoruz:

- **Pozitif örnek (Kaza Var):** kazadan **1 saniye sonraki** kare
- **Negatif örnek (Kaza Yok):** kazadan **3 saniye önceki** kare

Böylece **aynı sahne, aynı kamera, aynı ışık** koşulunda yalnızca kazanın varlığıyla farklılaşan iki kare
karşılaştırılır. Bu, Kaggle test setinden çok daha zor ve gerçekçi bir sınavdır.
""")
with c2:
    ui.callout("<b>Alan kayması (domain shift):</b> eğitim verisiyle gerçek kullanım verisi arasındaki farktır "
               "(farklı kameralar, çözünürlük, açı, şehir, ışık). Derin öğrenme modellerinin gerçek hayatta "
               "beklenenden düşük performans göstermesinin en yaygın nedenidir.", "warn")
    st.code("python scripts/gercek_dunya_testi.py --n-videos 200", language="bash")
    st.caption("Deneyi yeniden çalıştırmak için proje klasöründe bu komutu kullanın.")

ext = store.read_json(config.METRICS_DIR / "external_accident.json")
if not ext:
    ui.empty_state("Gerçek dünya testi henüz çalıştırılmadı.",
                   "<code>archive</code> klasörünü proje köküne koyup yukarıdaki komutu çalıştırın (CPU'da birkaç dakika sürer).")
else:
    m = ext["metrics"]
    ui.section("Sonuçlar", f"Model: {config.MODEL_DISPLAY_NAMES.get(ext['model'], ext['model'])} · "
               f"{ext['n_videos']} video · {m['n_samples']} kare", kicker="Dış veri seti")
    ui.metric_row([
        ("Doğruluk", ui.pct(m["accuracy"]), ""),
        ("Duyarlılık", ui.pct(m["recall"]), "yakalanan kazalar"),
        ("Kesinlik", ui.pct(m["precision"]), "doğru alarmlar"),
        ("F1", ui.pct(m["f1"]), ""),
        ("ROC-AUC", f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "—", ""),
    ])

    test = (store.model_metrics(ext["model"]) or {}).get("test")
    if test:
        comp = pd.DataFrame({
            "Metrik": ["Doğruluk", "Duyarlılık", "Kesinlik", "F1", "ROC-AUC"] * 2,
            "Değer": [test["accuracy"], test["recall"], test["precision"], test["f1"], test["roc_auc"],
                      m["accuracy"], m["recall"], m["precision"], m["f1"], m["roc_auc"]],
            "Veri": ["Kaggle test seti"] * 5 + ["ACCIDENT (gerçek dünya)"] * 5,
        })
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(comp, x="Metrik", y="Değer", color="Veri", barmode="group", text_auto=".2f",
                         color_discrete_sequence=["#457B9D", "#E76F51"])
            fig.update_yaxes(range=[0, 1.05])
            st.plotly_chart(ui.plotly_layout(fig, 360, "Test seti ve gerçek dünya karşılaştırması"), use_container_width=True)
        with c2:
            drop = test["f1"] - m["f1"]
            st.write("")
            ui.callout(f"Gerçek dünya verisinde F1 skoru test setine göre <b>{drop * 100:.1f} puan</b> "
                       f"{'düştü' if drop > 0 else 'değişti'}.", "warn" if drop > 0.05 else "ok")
            st.markdown("""
**Olası nedenler:**
- ACCIDENT kameraları çoğunlukla **uzaktan** çekiyor; çarpışan araçlar görüntüde küçük.
- Kazadan 1 saniye sonra hasar henüz belirgin olmayabilir.
- Farklı ülkeler, kamera kaliteleri ve açılar → **alan kayması**.

**İyileştirme yolları:** hedef alandan az sayıda etiketli örnekle ince ayar, daha yüksek çözünürlük,
kare dizisini birlikte değerlendiren zamansal modeller (CNN + LSTM / 3D CNN).
""")

    sub = ext.get("subgroups", {})
    if any(sub.values()):
        ui.section("Alt grup analizi", "Model hangi koşullarda daha başarılı?", kicker="Gece / gündüz · hava durumu")
        cols = st.columns(len([k for k in sub if sub[k]]))
        for col, (key, vals) in zip(cols, [(k, v) for k, v in sub.items() if v]):
            df = pd.DataFrame([{"Grup": g, "F1": v["f1"], "n": v["n"]} for g, v in vals.items()])
            fig = px.bar(df, x="Grup", y="F1", text_auto=".2f", hover_data=["n"], color_discrete_sequence=["#2563EB"])
            fig.update_yaxes(range=[0, 1.05])
            col.plotly_chart(ui.plotly_layout(fig, 300, {"day_time": "Gün zamanı", "weather": "Hava durumu"}.get(key, key)),
                             use_container_width=True)

    p = store.figure("external_examples.png")
    if p:
        with st.expander("Örnek tahminler (doğru, kaçırılan, yanlış alarm)"):
            st.image(str(p), use_container_width=True)

ui.section("Tek video üzerinde inceleme", kicker="Etkileşimli")
archive = store.archive_metadata()
if archive is None or not len(archive):
    ui.empty_state("ACCIDENT veri seti bulunamadı.", "<code>archive</code> klasörünü proje köküne koyun "
                   "(içinde <code>metadata-real.csv</code> ve <code>real_videos</code> olmalı).")
else:
    st.markdown(f"Diskte **{len(archive)}** video bulundu. Bir video seçip **Video Analizi** sayfasındaki "
                "*“ACCIDENT veri setinden bir video seçin”* bölümünden de açabilirsiniz; orada gerçek kaza anı grafikte "
                "mavi çizgiyle gösterilir.")
    cols = [c for c in ("type", "weather", "day_time", "region", "scene_layout", "quality") if c in archive]
    if cols:
        c1, c2 = st.columns(2)
        for col, c in zip((c1, c2) * 3, cols[:4]):
            vc = archive[c].fillna("bilinmiyor").astype(str).value_counts().head(8).reset_index()
            vc.columns = [c, "Video"]
            fig = px.bar(vc, x="Video", y=c, orientation="h", color_discrete_sequence=["#94A3B8"])
            col.plotly_chart(ui.plotly_layout(fig, 260, f"ACCIDENT · {c}"), use_container_width=True)
