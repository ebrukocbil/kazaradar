import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import store, ui
from src import config
from src.inference import detect_events, read_video_frames, smooth

ui.hero("Video Analizi",
        "Bir trafik kamerası videosu yükleyin. Video belirli aralıklarla karelere ayrılır, her kare sınıflandırılır ve "
        "<b>kaza olasılığının zaman içindeki değişimi</b> ile <b>kaza anı</b> gösterilir.", eyebrow="Canlı demo")

pred = store.predictor()
if pred is None:
    ui.empty_state("Video analizi için eğitilmiş model gerekiyor.")
    st.stop()

ui.pipeline([
    ("Kare örnekleme", "Her N saniyede bir kare"),
    ("Sınıflandırma", "Her kare için kaza olasılığı"),
    ("Yumuşatma", "Hareketli ortalama, tekil yanlış alarmları bastırır"),
    ("Olay tespiti", "Eşiği art arda aşan bölümler = kaza anı"),
])

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    up = st.file_uploader("Video yükleyin", type=["mp4", "avi", "mov", "mkv"])
with c2:
    every = st.select_slider("Örnekleme aralığı (sn)", [0.2, 0.25, 0.5, 1.0, 2.0], value=config.VIDEO_SAMPLE_EVERY_SEC)
    window = st.slider("Yumuşatma penceresi", 1, 7, config.VIDEO_SMOOTH_WINDOW, 2)
with c3:
    threshold = st.slider("Karar eşiği", 0.05, 0.95, float(pred.threshold), 0.01)
    min_len = st.slider("Olay için min. ardışık kare", 1, 6, 2)

video_path, true_time = None, None
archive = store.archive_metadata()
if archive is not None and len(archive):
    with st.expander("…veya elinizdeki ACCIDENT veri setinden bir video seçin"):
        names = archive["path"].tolist()
        pick = st.selectbox("Video", ["—"] + names)
        if pick != "—":
            row = archive[archive["path"] == pick].iloc[0]
            video_path = row["abs_path"]
            if "accident_frame" in row and "no_frames" in row and "duration" in row and row["duration"]:
                true_time = float(row["accident_frame"]) / (float(row["no_frames"]) / float(row["duration"]))

if up is not None:
    tmp = Path(tempfile.gettempdir()) / f"kazaradar_{up.name}"
    tmp.write_bytes(up.getbuffer())
    video_path, true_time = str(tmp), None

if video_path is None:
    ui.empty_state("Bir video yükleyin.", "MP4, AVI, MOV veya MKV. Uzun videolarda en fazla "
                   f"{config.VIDEO_MAX_FRAMES} kare analiz edilir.")
    st.stop()

st.video(video_path)
key = (video_path, every, pred.model_name)
if st.button("▶️ Videoyu analiz et", type="primary") or st.session_state.get("video_key") == key:
    if st.session_state.get("video_key") != key:
        with st.status("Video analiz ediliyor...", expanded=True) as status:
            st.write("Kareler okunuyor...")
            frames, times, info = read_video_frames(video_path, every_sec=every)
            st.write(f"{len(frames)} kare sınıflandırılıyor ({config.MODEL_DISPLAY_NAMES[pred.model_name]})...")
            bar = st.progress(0.0)
            probs = []
            for i in range(0, len(frames), 16):
                probs.extend(pred.predict_frames(frames[i:i + 16]).tolist())
                bar.progress(min(1.0, (i + 16) / max(len(frames), 1)))
            status.update(label="Analiz tamamlandı", state="complete", expanded=False)
        st.session_state.update(video_key=key, video_frames=frames, video_times=times,
                                video_probs=np.array(probs), video_info=info)

    frames, times = st.session_state["video_frames"], st.session_state["video_times"]
    probs, info = st.session_state["video_probs"], st.session_state["video_info"]
    sm = smooth(probs, window)
    events = detect_events(times, sm, threshold, min_len=min_len)

    ui.metric_row([
        ("Süre", f"{info['duration']:.1f} sn", f"{info['width']}×{info['height']} · {info['fps']:.0f} FPS"),
        ("Analiz edilen kare", str(len(frames)), f"her {info['sample_step']} karede bir"),
        ("En yüksek olasılık", ui.pct(float(sm.max()) if len(sm) else 0), f"{times[int(np.argmax(sm))]:.1f}. saniyede" if len(sm) else ""),
        ("Tespit edilen olay", str(len(events)), "🚨 kaza şüphesi" if events else "kaza bulunmadı"),
    ])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=probs, name="Ham olasılık", mode="lines", line=dict(color="#CBD5E1", width=1)))
    fig.add_trace(go.Scatter(x=times, y=sm, name="Yumuşatılmış", mode="lines", line=dict(color=ui.DANGER, width=3),
                             fill="tozeroy", fillcolor="rgba(230,57,70,0.08)"))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#0F172A", annotation_text="eşik")
    for e in events:
        fig.add_vrect(x0=e["start"], x1=e["end"] + every, fillcolor=ui.DANGER, opacity=0.12, line_width=0)
    if true_time is not None:
        fig.add_vline(x=true_time, line_color="#2563EB", line_width=2, annotation_text="gerçek kaza anı (etiket)")
    fig.update_xaxes(title="Zaman (sn)"); fig.update_yaxes(title="Kaza olasılığı", range=[0, 1.02])
    st.plotly_chart(ui.plotly_layout(fig, 380, "Kaza olasılığı zaman çizelgesi"), use_container_width=True)

    if events:
        ui.callout(f"🚨 <b>{len(events)} olası kaza anı</b> tespit edildi. İlk olay "
                   f"<b>{events[0]['start']:.1f}–{events[0]['end']:.1f}. saniyeler</b> arasında, en yüksek olasılık "
                   f"%{events[0]['peak_prob'] * 100:.0f}.", "danger")
        st.dataframe(pd.DataFrame([{"Başlangıç (sn)": round(e["start"], 1), "Bitiş (sn)": round(e["end"], 1),
                                    "Zirve anı (sn)": round(e["peak_time"], 1), "Zirve olasılık": round(e["peak_prob"], 3),
                                    "Ortalama olasılık": round(e["mean_prob"], 3)} for e in events]),
                     use_container_width=True, hide_index=True)
    else:
        ui.callout("Videoda eşiği aşan bir kaza anı bulunamadı.", "ok")
    if true_time is not None:
        hit = any(e["start"] - 1.0 <= true_time <= e["end"] + 1.0 + every for e in events)
        ui.callout(f"Veri setine göre gerçek kaza anı <b>{true_time:.1f}. saniye</b>. Model bu anı "
                   f"{'<b>doğru yakaladı</b> ✅' if hit else '<b>yakalayamadı</b> ❌'}.", "ok" if hit else "warn")

    ui.section("En yüksek olasılıklı kareler", kicker="Kanıt")
    show_cam = st.toggle("Grad-CAM uygula", value=True)
    top = np.argsort(-sm)[:4]
    cols = st.columns(4)
    for col, i in zip(cols, sorted(top)):
        img = pred.gradcam(frames[i])[0] if show_cam else frames[i]
        col.image(img, use_container_width=True)
        col.markdown(f"**{times[i]:.1f} sn** · p(kaza) = %{sm[i] * 100:.0f}")
