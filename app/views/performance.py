import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import store, ui
from src import config

ui.hero("Performans Metrikleri",
        "Üç modelin <b>test seti</b> üzerindeki sonuçları. Test seti eğitimde, hiperparametre seçiminde ve "
        "eşik belirlemede hiç kullanılmadı; bu yüzden modellerin görmediği veriye genellemesini ölçer.",
        eyebrow="Rubrik 4 · Performans metrikleri ve sonuçların yorumu")

metrics = {m: store.model_metrics(m) for m in config.MODEL_NAMES}
metrics = {k: v for k, v in metrics.items() if v}
if not metrics:
    ui.empty_state("Test sonuçları henüz yok.")
    st.stop()
s = store.summary() or {}
best = s.get("best_model", list(metrics)[0])

ui.section("Model karşılaştırması", kicker="Test seti")
rows = []
for name, m in metrics.items():
    t = m["test"]
    rows.append({"Model": config.MODEL_DISPLAY_NAMES[name] + (" ⭐" if name == best else ""),
                 "Doğruluk": t["accuracy"], "Dengeli doğr.": t.get("balanced_accuracy"), "Kesinlik": t["precision"],
                 "Duyarlılık": t["recall"], "Özgüllük": t["specificity"], "F1": t["f1"], "ROC-AUC": t["roc_auc"],
                 "PR-AUC": t["pr_auc"], "MCC": t["mcc"], "Eşik": m["threshold"],
                 "Parametre (M)": m["params"]["total"] / 1e6, "CPU (ms)": m["latency_ms_cpu"]})
table = pd.DataFrame(rows)

# Referans: hiçbir şeye bakmadan her görüntüye "Kaza Var" diyen model
cm0 = next(iter(metrics.values()))["test"]["confusion_matrix"]
n_pos, n_all = cm0["tp"] + cm0["fn"], sum(cm0.values())
p_pos = n_pos / n_all
baseline = {"Model": "Referans: her şeye “Kaza Var” de", "Doğruluk": p_pos, "Dengeli doğr.": 0.5, "Kesinlik": p_pos,
            "Duyarlılık": 1.0, "Özgüllük": 0.0, "F1": 2 * p_pos / (1 + p_pos), "ROC-AUC": 0.5, "PR-AUC": p_pos,
            "MCC": 0.0, "Eşik": 0.0, "Parametre (M)": 0.0, "CPU (ms)": 0.0}
shown = pd.concat([table, pd.DataFrame([baseline])], ignore_index=True)
score_cols = ["Doğruluk", "Dengeli doğr.", "Kesinlik", "Duyarlılık", "Özgüllük", "F1", "ROC-AUC", "PR-AUC", "MCC"]
st.dataframe(shown.style.format({c: "{:.3f}" for c in score_cols + ["Eşik"]} | {"Parametre (M)": "{:.1f}", "CPU (ms)": "{:.0f}"},
                                na_rep="—")
             .background_gradient(subset=score_cols, cmap="Greens", vmin=0.4, vmax=1.0),
             use_container_width=True, hide_index=True)
st.caption("⭐ En iyi model doğrulama setindeki ROC-AUC'ye göre seçildi (eşikten bağımsız). Eşik: her model için doğrulama "
           "setinde dengeli doğruluğu en yüksek yapan karar eşiği. Test seti hiçbir seçimde kullanılmadı.")
ui.callout(f"<b>F1 tuzağı:</b> Test setinin %{p_pos * 100:.0f}'i kaza görüntüsü. Hiçbir şeye bakmadan her görüntüye "
           f"“Kaza Var” diyen bir model bile F1 = <b>{2 * p_pos / (1 + p_pos):.2f}</b> alır. Bu yüzden modelleri "
           "<b>dengeli doğruluk</b> ve <b>ROC-AUC</b> ile değerlendiriyoruz; bu iki ölçüde referans model yalnızca 0.50 alır.", "warn")

c1, c2 = st.columns([3, 2])
with c1:
    long = table.melt(id_vars="Model", value_vars=["Dengeli doğr.", "Kesinlik", "Duyarlılık", "F1", "ROC-AUC"],
                      var_name="Metrik", value_name="Değer")
    fig = px.bar(long, x="Metrik", y="Değer", color="Model", barmode="group", text_auto=".2f",
                 color_discrete_sequence=["#94A3B8", "#457B9D", "#E76F51"])
    fig.update_yaxes(range=[max(0, long["Değer"].min() - 0.1), 1.02])
    st.plotly_chart(ui.plotly_layout(fig, 380, "Metrik karşılaştırması"), use_container_width=True)
with c2:
    fig = go.Figure()
    cats = ["Dengeli doğr.", "Kesinlik", "Duyarlılık", "Özgüllük", "ROC-AUC"]
    for (name, _), (_, r) in zip(metrics.items(), table.iterrows()):
        fig.add_trace(go.Scatterpolar(r=[r[c] for c in cats] + [r[cats[0]]], theta=cats + [cats[0]], fill="toself",
                                      name=config.MODEL_DISPLAY_NAMES[name].split(" (")[0],
                                      line=dict(color=ui.MODEL_COLORS[name]), opacity=0.7))
    fig.update_layout(polar=dict(radialaxis=dict(range=[max(0, table[cats].min().min() - 0.1), 1])))
    st.plotly_chart(ui.plotly_layout(fig, 380, "Güçlü / zayıf yönler"), use_container_width=True)

if any(m.get("test_by_source") for m in metrics.values()):
    ui.section("Veri kaynağına göre sonuçlar", "Test setindeki Kaggle görüntüleri ve ACCIDENT karelerinde ayrı ayrı başarı. "
               "Parantez içinde bootstrap %95 güven aralığı (test setinin tamamı için).", kicker="Kaynak bazlı analiz")
    src_names = {"kaggle": "Kaggle CCTV", "accident": "ACCIDENT kareleri"}
    rows = []
    for n, mm in metrics.items():
        ci = mm.get("test_ci95", {})
        r = {"Model": config.MODEL_DISPLAY_NAMES[n],
             "Tüm test F1": f"{mm['test']['f1']:.3f}" + (f"  ({ci['f1'][0]:.2f}–{ci['f1'][1]:.2f})" if "f1" in ci else ""),
             "Tüm test ROC-AUC": f"{mm['test']['roc_auc']:.3f}" + (f"  ({ci['roc_auc'][0]:.2f}–{ci['roc_auc'][1]:.2f})" if "roc_auc" in ci else "")}
        for src, sm in (mm.get("test_by_source") or {}).items():
            r[f"{src_names.get(src, src)} F1"] = f"{sm['f1']:.3f}"
            r[f"{src_names.get(src, src)} ROC-AUC"] = f"{sm['roc_auc']:.3f}" if sm.get("roc_auc") is not None else "—"
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    ui.callout("Güven aralığı ne kadar genişse sonuç o kadar belirsizdir. Küçük test setlerinde tek bir sayı yerine "
               "aralık raporlamak daha dürüst bir değerlendirmedir.")

exp = store.read_json(config.ARTIFACTS_DIR / "experiments" / "experiment_comparison.json")
if exp:
    ui.section("Deney 1 → Deney 2: Daha fazla sahne genellemeyi nasıl etkiledi?",
               "ROC-AUC eşikten bağımsızdır; 0.5 rastgele tahmin, 1.0 mükemmel ayrım demektir.", kicker="Deney karşılaştırması")
    rows = []
    for n, e in exp["models"].items():
        rows.append({"Model": config.MODEL_DISPLAY_NAMES[n], "Deney": "1 · yalnızca Kaggle ile eğitim", "Test verisi": "Kaggle (görülmemiş sahneler)",
                     "ROC-AUC": e["exp1_test_roc_auc"]})
        rows.append({"Model": config.MODEL_DISPLAY_NAMES[n], "Deney": "2 · Kaggle + ACCIDENT ile eğitim", "Test verisi": "Kaggle (görülmemiş sahneler)",
                     "ROC-AUC": e["exp2_kaggle_roc_auc"]})
        rows.append({"Model": config.MODEL_DISPLAY_NAMES[n], "Deney": "2 · Kaggle + ACCIDENT ile eğitim", "Test verisi": "ACCIDENT (görülmemiş videolar)",
                     "ROC-AUC": e["exp2_accident_roc_auc"]})
    df_exp = pd.DataFrame(rows)
    df_exp["Seri"] = df_exp["Deney"].str[:1] + " · " + df_exp["Test verisi"].str.split(" ").str[0]
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.bar(df_exp, x="Model", y="ROC-AUC", color="Seri", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#CBD5E1", "#2563EB", "#E76F51"])
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="rastgele")
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(ui.plotly_layout(fig, 380), use_container_width=True)
    with c2:
        e = exp["models"].get("efficientnet_b0", next(iter(exp["models"].values())))
        st.write("")
        ui.callout(f"Eğitime ACCIDENT videolarından ~1.200 yeni sahne eklemek, modelin <b>hiç görmediği Kaggle sahnelerindeki</b> "
                   f"ayırt etme gücünü büyük ölçüde artırdı (EfficientNet-B0: ROC-AUC <b>{e['exp1_test_roc_auc']:.2f} → "
                   f"{e['exp2_kaggle_roc_auc']:.2f}</b>). Az sayıda sahneyle eğitilen model sahneleri ezberliyordu.", "ok")
        ui.callout("ACCIDENT test videoları ise hâlâ zor (ROC-AUC ≈ 0.6): kameralar çok uzakta, araçlar küçük ve kaza tek "
                   "bir karede belirgin değil. Bu, tek kareye bakan modellerin sınırını gösteriyor.", "warn")
        st.caption(exp["description"] + " Test setleri farklı olduğu için karşılaştırma yön göstericidir.")

ui.section("Confusion matrix (karışıklık matrisi)", kicker="Hata türleri")
name = st.segmented_control("Model", list(metrics), default=best,
                            format_func=lambda m: config.MODEL_DISPLAY_NAMES[m], key="cm_model") or best
m = metrics[name]
cm = m["test"]["confusion_matrix"]
c1, c2 = st.columns([2, 3])
with c1:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    text = [[f"Doğru Negatif<br><b>{cm['tn']}</b>", f"Yanlış Alarm (FP)<br><b>{cm['fp']}</b>"],
            [f"Kaçırılan Kaza (FN)<br><b>{cm['fn']}</b>", f"Doğru Pozitif<br><b>{cm['tp']}</b>"]]
    fig = go.Figure(go.Heatmap(z=z, x=["Tahmin: Kaza Yok", "Tahmin: Kaza Var"], y=["Gerçek: Kaza Yok", "Gerçek: Kaza Var"],
                               text=text, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(ui.plotly_layout(fig, 360), use_container_width=True)
with c2:
    t = m["test"]
    st.write("")
    ui.metric_row([("Duyarlılık (recall)", ui.pct(t["recall"]), "kazaların yakalanma oranı"),
                   ("Kesinlik (precision)", ui.pct(t["precision"]), "alarmların doğru çıkma oranı")])
    st.write("")
    ui.callout(f"Test setindeki <b>{cm['tp'] + cm['fn']}</b> kaza görüntüsünün <b>{cm['tp']}</b> tanesi yakalandı, "
               f"<b>{cm['fn']}</b> tanesi kaçırıldı. Kaza olmayan <b>{cm['tn'] + cm['fp']}</b> görüntünün "
               f"<b>{cm['fp']}</b> tanesinde yanlış alarm verildi.")
    ui.callout("Kaza tespitinde <b>kaçırılan kaza (FN)</b>, yanlış alarmdan (FP) çok daha maliyetlidir: yanlış alarm bir "
               "operatörün birkaç saniyesini alır, kaçırılan kaza ise gecikmiş müdahale demektir. Bu yüzden "
               "<b>duyarlılık</b> bizim için en kritik metriktir.", "warn")

ui.section("ROC ve Precision-Recall eğrileri", kicker="Eşikten bağımsız değerlendirme")
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    for n, mm in metrics.items():
        fig.add_trace(go.Scatter(x=mm["test"]["roc_curve"]["fpr"], y=mm["test"]["roc_curve"]["tpr"], mode="lines",
                                 name=f"{config.MODEL_DISPLAY_NAMES[n].split(' (')[0]} (AUC={mm['test']['roc_auc']:.3f})",
                                 line=dict(color=ui.MODEL_COLORS[n], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Rastgele", line=dict(dash="dash", color="gray")))
    fig.update_xaxes(title="Yanlış pozitif oranı"); fig.update_yaxes(title="Doğru pozitif oranı")
    st.plotly_chart(ui.plotly_layout(fig, 400, "ROC eğrisi"), use_container_width=True)
with c2:
    fig = go.Figure()
    for n, mm in metrics.items():
        fig.add_trace(go.Scatter(x=mm["test"]["pr_curve"]["recall"], y=mm["test"]["pr_curve"]["precision"], mode="lines",
                                 name=f"{config.MODEL_DISPLAY_NAMES[n].split(' (')[0]} (AP={mm['test']['pr_auc']:.3f})",
                                 line=dict(color=ui.MODEL_COLORS[n], width=3)))
    fig.update_xaxes(title="Duyarlılık (recall)"); fig.update_yaxes(title="Kesinlik (precision)")
    st.plotly_chart(ui.plotly_layout(fig, 400, "Precision-Recall eğrisi"), use_container_width=True)

ui.section("Karar eşiğinin etkisi", "Eşiği düşürmek daha çok kazayı yakalar ama yanlış alarmı artırır; yükseltmek "
           "tersini yapar. Kaydırıcıyla deneyin.", kicker="Etkileşimli analiz")
sweep = pd.DataFrame(m["threshold_sweep_test"])
thr = st.slider("Karar eşiği", 0.05, 0.95, float(round(m["threshold"] / 0.05) * 0.05), 0.05)
row = sweep.iloc[(sweep["threshold"] - thr).abs().argmin()]
c1, c2 = st.columns([3, 2])
with c1:
    fig = go.Figure()
    for col, color, label in (("precision", "#457B9D", "Kesinlik"), ("recall", ui.DANGER, "Duyarlılık"), ("f1", "#2A9D8F", "F1")):
        fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep[col], name=label, line=dict(color=color, width=3)))
    fig.add_vline(x=thr, line_dash="dash", line_color="#0F172A")
    fig.update_xaxes(title="Eşik"); fig.update_yaxes(range=[0, 1.02])
    st.plotly_chart(ui.plotly_layout(fig, 340, config.MODEL_DISPLAY_NAMES[name]), use_container_width=True)
with c2:
    st.write("")
    ui.metric_row([("Kesinlik", ui.pct(row["precision"]), ""), ("Duyarlılık", ui.pct(row["recall"]), "")])
    st.write("")
    ui.metric_row([("F1", ui.pct(row["f1"]), f"eşik = {row['threshold']:.2f}"),
                   ("Seçilen eşik", f"{m['threshold']:.2f}", "doğrulama setinde")])

ui.learn_more("Metrikler ne anlama geliyor?", """
| Metrik | Formül | Anlamı |
|---|---|---|
| **Doğruluk (Accuracy)** | (TP+TN) / Tümü | Tüm tahminlerin yüzde kaçı doğru |
| **Dengeli doğruluk** | (Duyarlılık + Özgüllük) / 2 | İki sınıfı eşit tartar; sınıflar dengesizken doğruluktan daha güvenilir (rastgele/sabit tahmin = 0.5) |
| **Kesinlik (Precision)** | TP / (TP+FP) | "Kaza var" dediğimizde yüzde kaç haklıyız |
| **Duyarlılık (Recall)** | TP / (TP+FN) | Gerçek kazaların yüzde kaçını yakaladık |
| **Özgüllük (Specificity)** | TN / (TN+FP) | Kaza olmayanların yüzde kaçını doğru bildik |
| **F1 skoru** | 2·P·R / (P+R) | Kesinlik ve duyarlılığın harmonik ortalaması |
| **ROC-AUC** | ROC eğrisi altı alan | Rastgele seçilen bir kaza görüntüsüne, kaza olmayandan daha yüksek skor verme olasılığı (0.5 = rastgele, 1 = mükemmel) |
| **PR-AUC (AP)** | PR eğrisi altı alan | Pozitif sınıfa odaklı, dengesiz veride daha bilgilendirici |
| **MCC** | Matthews korelasyon katsayısı | Dört hücreyi birlikte dikkate alan dengeli tek skor (−1 … +1) |
""")

ui.section("Hata analizi", kicker="Model nerede yanılıyor?")
p = store.figure("error_analysis.png")
if p:
    st.image(str(p), use_container_width=True, caption="En iyi modelin test setinde yanlış sınıflandırdığı görüntüler.")
    st.markdown("""
**Yorumlarken bakılacak noktalar:**
- **Kaçırılan kazalar** genellikle uzak kamera açısı, küçük çarpışma veya karanlık görüntülerde görülür.
- **Yanlış alarmlar** genellikle sıkışık trafik, duran araç kümeleri veya kazaya benzeyen görüntülerde (ör. park halindeki hasarlı araçlar) ortaya çıkar.
- Bu örnekler **Açıklanabilirlik** sayfasında Grad-CAM ile modelin nereye baktığı açısından incelenir.
""")
else:
    ui.empty_state("Hata analizi görseli henüz yok.")
