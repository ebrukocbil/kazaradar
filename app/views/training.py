import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from components import store, ui
from src import config

ui.hero("Eğitim Süreci",
        "Modellerin epoch epoch nasıl öğrendiğini, hiperparametrelerin nasıl seçildiğini ve "
        "<b>aşırı öğrenmeyi</b> nasıl kontrol altına aldığımızı gösteriyoruz.",
        eyebrow="Rubrik 3 · Eğitim, hiperparametre ayarı ve aşırı öğrenme kontrolü")

histories = {m: store.history(m) for m in config.MODEL_NAMES}
histories = {k: v for k, v in histories.items() if v}
if not histories:
    ui.empty_state("Eğitim geçmişi henüz yok.")
    st.stop()

ui.section("Öğrenme eğrileri", "Eğitim ve doğrulama kaybının birlikte azalması iyi öğrenmeyi; aradaki farkın "
           "açılması aşırı öğrenmeyi gösterir. Kesikli çizgi, erken durdurmanın seçtiği en iyi epoch'tur.",
           kicker="Epoch bazında")
name = st.segmented_control("Model", list(histories), default=list(histories)[0],
                            format_func=lambda m: config.MODEL_DISPLAY_NAMES[m]) or list(histories)[0]
h = histories[name]

fig = make_subplots(rows=1, cols=3, subplot_titles=("Kayıp (loss)", "Doğruluk", "F1 skoru"))
for col, metric in enumerate(("loss", "acc", "f1"), 1):
    fig.add_trace(go.Scatter(x=h["epoch"], y=h[f"train_{metric}"], name="Eğitim", mode="lines+markers",
                             line=dict(color="#1D3557"), showlegend=col == 1), row=1, col=col)
    fig.add_trace(go.Scatter(x=h["epoch"], y=h[f"val_{metric}"], name="Doğrulama", mode="lines+markers",
                             line=dict(color=ui.DANGER), showlegend=col == 1), row=1, col=col)
    fig.add_vline(x=h["best_epoch"], line_dash="dash", line_color="gray", row=1, col=col)
    if "2-ince-ayar" in h.get("stage", []):
        s = h["epoch"][h["stage"].index("2-ince-ayar")]
        fig.add_vrect(x0=h["epoch"][0] - 0.5, x1=s - 0.5, fillcolor="#DBEAFE", opacity=0.45, line_width=0, row=1, col=col)
st.plotly_chart(ui.plotly_layout(fig, 380), use_container_width=True)

best_i = h["epoch"].index(h["best_epoch"])
ui.metric_row([
    ("Çalışan epoch", str(len(h["epoch"])), f"üst sınır {h['config']['epochs']}"),
    ("En iyi epoch", str(h["best_epoch"]), "erken durdurma ile seçildi" if h.get("stopped_early") else "doğrulama kaybına göre"),
    ("En iyi doğrulama F1", ui.pct(h["val_f1"][best_i]), f"doğrulama kaybı {h['val_loss'][best_i]:.3f}"),
    ("Eğitim süresi", f"{h.get('train_seconds', sum(h['seconds'])) / 60:.1f} dk", "Colab T4 GPU"),
])
if "2-ince-ayar" in h.get("stage", []):
    ui.callout("Mavi gölgeli bölge <b>1. aşamayı</b> gösterir: gövde dondurulmuş, yalnızca yeni sınıflandırıcı katman "
               "eğitiliyor. Sonrasında tüm ağ küçük öğrenme oranıyla <b>ince ayarlanır</b>.")

with st.expander("Öğrenme oranının epoch'lara göre değişimi (ReduceLROnPlateau)"):
    fig = px.line(x=h["epoch"], y=h["lr"], markers=True, labels={"x": "Epoch", "y": "Öğrenme oranı"}, log_y=True)
    st.plotly_chart(ui.plotly_layout(fig, 280), use_container_width=True)
    st.caption("Doğrulama kaybı 2 epoch iyileşmediğinde öğrenme oranı yarıya indirilir; model daha küçük adımlarla "
               "minimuma yaklaşır.")

ui.section("Aşırı öğrenme (overfitting) deneyi", kicker="Düzenlileştirmenin etkisinin kanıtı")
noreg = store.read_json(config.HISTORY_DIR / "simple_cnn_no_regularization.json")
reg = histories.get("simple_cnn")
if noreg and reg:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=("Düzenlileştirme YOK", "Düzenlileştirme VAR"))
    for col, hh in ((1, noreg), (2, reg)):
        fig.add_trace(go.Scatter(x=hh["epoch"], y=hh["train_loss"], name="Eğitim kaybı", line=dict(color="#1D3557"),
                                 showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Scatter(x=hh["epoch"], y=hh["val_loss"], name="Doğrulama kaybı", line=dict(color=ui.DANGER),
                                 showlegend=col == 1), row=1, col=col)
    st.plotly_chart(ui.plotly_layout(fig, 360), use_container_width=True)
    gap_noreg = noreg["val_loss"][-1] - noreg["train_loss"][-1]
    i = reg["epoch"].index(reg["best_epoch"])
    gap_reg = reg["val_loss"][i] - reg["train_loss"][i]
    c1, c2 = st.columns(2)
    with c1:
        ui.callout(f"<b>Düzenlileştirme yokken</b> eğitim kaybı {noreg['train_loss'][-1]:.3f}'e inerken doğrulama kaybı "
                   f"{noreg['val_loss'][-1]:.3f}. Aradaki fark <b>{gap_noreg:.3f}</b> → model eğitim verisini "
                   f"<b>ezberliyor</b>; en düşük doğrulama kaybına epoch {int(pd.Series(noreg['val_loss']).idxmin()) + 1}'de ulaşılmış.", "danger")
    with c2:
        ui.callout(f"<b>Düzenlileştirme ile</b> en iyi epoch'ta eğitim–doğrulama kaybı farkı <b>{gap_reg:.3f}</b>. "
                   f"Veri artırma, dropout, weight decay ve label smoothing ezberi engelliyor; erken durdurma en iyi "
                   f"noktada eğitimi bitiriyor.", "ok")
else:
    ui.empty_state("Aşırı öğrenme deneyi sonuçları henüz yok.")

ui.learn_more("Aşırı öğrenmeye karşı kullandığımız 6 yöntem", """
| Yöntem | Nasıl çalışır? |
|---|---|
| **Veri artırma** | Her epoch'ta görüntünün farklı bir hali gösterilir; ezber zorlaşır. |
| **Dropout** | Eğitimde nöronların bir kısmı rastgele kapatılır; ağ tek bir özelliğe bağımlı kalamaz. Test sırasında tüm nöronlar açıktır. |
| **Weight decay (L2)** | Kayba ağırlıkların büyüklüğüyle orantılı bir ceza eklenir; aşırı büyük ağırlıklar ve karmaşık karar sınırları engellenir. |
| **Label smoothing** | Hedef olasılık %100 yerine %95 alınır; model aşırı emin (overconfident) olmaz. |
| **Erken durdurma** | Doğrulama kaybı 6 epoch boyunca iyileşmezse eğitim durur ve en iyi epoch'un ağırlıkları geri yüklenir. |
| **Transfer learning** | Az veriyle sıfırdan öğrenmek yerine genel görsel bilgiyle başlamak, ezber ihtiyacını azaltır. |
""")

ui.section("Hiperparametre araması", kicker="Izgara araması (grid search)")
hp = store.read_csv(config.METRICS_DIR / "hparam_search.csv")
if hp is not None and len(hp):
    c1, c2 = st.columns([3, 2])
    with c1:
        pivot = hp.pivot_table(index="dropout", columns="lr", values="val_f1")
        fig = go.Figure(go.Heatmap(z=pivot.values, x=[f"{v:.0e}" for v in pivot.columns], y=[str(v) for v in pivot.index],
                                   colorscale="Blues", text=pivot.round(3).values, texttemplate="%{text}",
                                   colorbar=dict(title="Doğr. F1")))
        fig.update_xaxes(title="Öğrenme oranı", type="category"); fig.update_yaxes(title="Dropout", type="category")
        st.plotly_chart(ui.plotly_layout(fig, 320, "EfficientNet-B0 · doğrulama F1"), use_container_width=True)
    with c2:
        best = hp.iloc[0]
        st.write("")
        ui.callout(f"En iyi kombinasyon: öğrenme oranı <b>{best['lr']:.0e}</b>, dropout <b>{best['dropout']}</b> "
                   f"(doğrulama F1 = {best['val_f1']:.3f}). Bu değerler ResNet-50 ve EfficientNet-B0'ın son eğitiminde kullanıldı.", "ok")
        ui.callout("Seçim yalnızca <b>doğrulama setine</b> göre yapıldı. Test seti bu aşamada hiç kullanılmadı; "
                   "aksi halde test sonucu iyimser (yanlı) olurdu.")
    show = hp.rename(columns={"lr": "Öğrenme oranı", "dropout": "Dropout", "val_loss": "Doğr. kaybı",
                              "val_acc": "Doğr. doğruluk", "val_f1": "Doğr. F1", "best_epoch": "En iyi epoch",
                              "epochs_run": "Epoch", "seconds": "Süre (sn)"})
    st.dataframe(show.style.format(precision=4).highlight_max(subset=["Doğr. F1"], color="#D1FAE5"),
                 use_container_width=True, hide_index=True)
else:
    ui.empty_state("Hiperparametre arama sonuçları henüz yok.")
