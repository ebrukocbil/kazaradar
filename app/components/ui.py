"""Ortak arayüz bileşenleri: tema CSS'i, başlık bandı, kartlar, bilgi kutuları."""
from __future__ import annotations

import html

import streamlit as st

ACCENT = "#2563EB"
DANGER = "#E63946"
SAFE = "#2A9D8F"
NAVY = "#0F172A"
CLASS_COLORS = {"Kaza Yok": SAFE, "Kaza Var": DANGER}
MODEL_COLORS = {"simple_cnn": "#94A3B8", "resnet50": "#457B9D", "efficientnet_b0": "#E76F51"}

_CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px;}
h1, h2, h3 {letter-spacing: -0.01em;}

.kr-hero {
  background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
  color: #fff; border-radius: 18px; padding: 30px 34px; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(15, 23, 42, .18); position: relative; overflow: hidden;
}
.kr-hero:after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; background: rgba(255,255,255,.07);}
.kr-hero .eyebrow {text-transform: uppercase; font-size: .78rem; letter-spacing: .14em; opacity: .8; font-weight: 600;}
.kr-hero h1 {color: #fff; font-size: 2.1rem; margin: .25rem 0 .4rem 0; font-weight: 800;}
.kr-hero p {font-size: 1.05rem; opacity: .92; margin: 0; max-width: 860px; line-height: 1.55;}

.kr-card {background: #fff; border: 1px solid #E5E9F2; border-radius: 14px; padding: 18px 20px;
  box-shadow: 0 2px 8px rgba(15,23,42,.04); height: 100%;}
.kr-card h4 {margin: 0 0 .35rem 0; font-size: 1.02rem; color: #0F172A;}
.kr-card p {margin: 0; color: #475569; font-size: .93rem; line-height: 1.5;}
.kr-card .icon {font-size: 1.6rem; margin-bottom: .35rem;}

.kr-metric {background: #fff; border: 1px solid #E5E9F2; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 2px 8px rgba(15,23,42,.04);}
.kr-metric .label {color: #64748B; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.kr-metric .value {font-size: 1.75rem; font-weight: 800; color: #0F172A; line-height: 1.2; margin-top: 2px;}
.kr-metric .sub {color: #64748B; font-size: .82rem; margin-top: 2px;}

.kr-section {margin: 28px 0 10px 0;}
.kr-section .kicker {color: #2563EB; font-weight: 700; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;}
.kr-section h2 {margin: .1rem 0 .2rem 0; font-size: 1.45rem;}
.kr-section p {color: #475569; margin: 0;}

.kr-pipeline {display: flex; gap: 10px; align-items: stretch; flex-wrap: wrap; margin: 6px 0 4px 0;}
.kr-step {flex: 1 1 140px; background: #fff; border: 1px solid #E5E9F2; border-radius: 12px; padding: 14px;
  text-align: center; position: relative; box-shadow: 0 2px 6px rgba(15,23,42,.04);}
.kr-step .n {display: inline-block; width: 26px; height: 26px; line-height: 26px; border-radius: 50%;
  background: #2563EB; color: #fff; font-weight: 700; font-size: .8rem; margin-bottom: 6px;}
.kr-step b {display: block; font-size: .92rem; color: #0F172A;}
.kr-step span {display: block; font-size: .8rem; color: #64748B; margin-top: 3px; line-height: 1.35;}

.kr-callout {border-left: 4px solid #2563EB; background: #EFF6FF; padding: 12px 16px; border-radius: 8px;
  color: #1E3A8A; margin: 8px 0 14px 0; font-size: .94rem; line-height: 1.5;}
.kr-callout.warn {border-color: #F59E0B; background: #FFFBEB; color: #78350F;}
.kr-callout.ok {border-color: #2A9D8F; background: #ECFDF5; color: #065F46;}
.kr-callout.danger {border-color: #E63946; background: #FEF2F2; color: #7F1D1D;}

.kr-badge {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;}
.kr-badge.var {background: #FEE2E2; color: #B91C1C;}
.kr-badge.yok {background: #D1FAE5; color: #047857;}
.kr-badge.info {background: #DBEAFE; color: #1D4ED8;}

.kr-result {border-radius: 16px; padding: 22px; text-align: center; color: #fff;}
.kr-result.var {background: linear-gradient(135deg, #E63946, #B91C1C);}
.kr-result.yok {background: linear-gradient(135deg, #2A9D8F, #047857);}
.kr-result .big {font-size: 1.9rem; font-weight: 800;}
.kr-result .small {opacity: .9;}

.kr-empty {border: 2px dashed #CBD5E1; border-radius: 14px; padding: 26px; text-align: center; color: #475569; background: #fff;}
.kr-empty b {color: #0F172A;}

.kr-news {display: flex; gap: 16px; background: #fff; border: 1px solid #E5E9F2; border-radius: 14px;
  padding: 16px; margin-bottom: 14px; box-shadow: 0 2px 8px rgba(15,23,42,.04); align-items: flex-start;}
.kr-news .photo {width: 130px; height: 130px; border-radius: 10px; flex-shrink: 0; background: #E2E8F0;
  overflow: hidden;}
.kr-news .photo img {width: 100%; height: 100%; object-fit: cover; display: block;}
.kr-news .body {flex: 1; min-width: 0;}
.kr-news h4 {margin: 0 0 2px 0; font-size: 1rem; color: #0F172A;}
.kr-news .meta {color: #64748B; font-size: .78rem; margin-bottom: 6px; text-transform: uppercase; letter-spacing: .03em;}
.kr-news p {margin: 0 0 8px 0; color: #475569; font-size: .92rem; line-height: 1.5;}
.kr-news a {color: #2563EB; font-weight: 700; font-size: .82rem; text-decoration: none;}
.kr-news a:hover {text-decoration: underline;}

section[data-testid="stSidebar"] {background: #E5E7EB;}
section[data-testid="stSidebar"] * {color: #0F172A;}
section[data-testid="stSidebar"] .kr-brand {padding: 4px 4px 14px 4px; border-bottom: 1px solid rgba(15,23,42,.12); margin-bottom: 8px;}
section[data-testid="stSidebar"] .kr-brand b {font-size: 1.15rem; color: #0F172A;}
section[data-testid="stSidebar"] .kr-brand span {display: block; font-size: .8rem; color: #334155;}
section[data-testid="stSidebar"] [data-baseweb="select"] * {color: #0F172A;}
div[data-testid="stExpander"] {background: #fff; border-radius: 12px;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str = "") -> None:
    st.markdown(f"""<div class="kr-hero"><div class="eyebrow">{html.escape(eyebrow)}</div>
    <h1>{html.escape(title)}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)


def section(title: str, text: str = "", kicker: str = "") -> None:
    st.markdown(f"""<div class="kr-section"><div class="kicker">{html.escape(kicker)}</div>
    <h2>{html.escape(title)}</h2><p>{text}</p></div>""", unsafe_allow_html=True)


def card(title: str, text: str, icon: str = "") -> None:
    st.markdown(f"""<div class="kr-card"><div class="icon">{icon}</div><h4>{html.escape(title)}</h4>
    <p>{text}</p></div>""", unsafe_allow_html=True)


def metric(label: str, value: str, sub: str = "") -> None:
    st.markdown(f"""<div class="kr-metric"><div class="label">{html.escape(label)}</div>
    <div class="value">{value}</div><div class="sub">{sub}</div></div>""", unsafe_allow_html=True)


def metric_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        with col:
            metric(label, value, sub)


def callout(text: str, kind: str = "") -> None:
    st.markdown(f'<div class="kr-callout {kind}">{text}</div>', unsafe_allow_html=True)


def pipeline(steps: list[tuple[str, str]]) -> None:
    items = "".join(f'<div class="kr-step"><div class="n">{i}</div><b>{html.escape(t)}</b><span>{d}</span></div>'
                    for i, (t, d) in enumerate(steps, 1))
    st.markdown(f'<div class="kr-pipeline">{items}</div>', unsafe_allow_html=True)


def news_card(name: str, meta: str, text: str, source_name: str, source_url: str, photo_url: str) -> None:
    """Gerçek bir haber olayını kaynağı ve fotoğrafıyla gösteren kart (Motivasyon bölümü için)."""
    st.markdown(f"""<div class="kr-news">
    <div class="photo"><img src="{html.escape(photo_url)}" alt="{html.escape(name)}"
        onerror="this.closest('.photo').style.display='flex';this.style.display='none';
                 this.closest('.photo').innerHTML='📷';this.closest('.photo').style.alignItems='center';
                 this.closest('.photo').style.justifyContent='center';this.closest('.photo').style.fontSize='2rem';"></div>
    <div class="body">
        <h4>{html.escape(name)}</h4>
        <div class="meta">{html.escape(meta)}</div>
        <p>{text}</p>
        <a href="{html.escape(source_url)}" target="_blank" rel="noopener noreferrer">Kaynak: {html.escape(source_name)} ↗</a>
    </div>
    </div>""", unsafe_allow_html=True)


def empty_state(what: str, how: str = "Colab eğitim notebook'unu çalıştırıp <code>artifacts</code> klasörünü projeye kopyalayın.") -> None:
    st.markdown(f'<div class="kr-empty">📭 <b>{what}</b><br><span>{how}</span></div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="kr-badge {kind}">{html.escape(text)}</span>'


def result_box(is_accident: bool, prob: float) -> None:
    kind = "var" if is_accident else "yok"
    label = "🚨 KAZA TESPİT EDİLDİ" if is_accident else "✅ KAZA YOK"
    st.markdown(f"""<div class="kr-result {kind}"><div class="big">{label}</div>
    <div class="small">Kaza olasılığı: <b>%{prob * 100:.1f}</b></div></div>""", unsafe_allow_html=True)


def learn_more(title: str, body_md: str) -> None:
    """Kavram açıklaması — sunumda ve soru-cevapta kullanılabilecek teorik bilgi."""
    with st.expander(f"📘 {title}"):
        st.markdown(body_md)


def pct(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"%{v * 100:.{digits}f}"


def plotly_layout(fig, height: int = 380, title: str | None = None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0F172A"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      title=dict(text=title, x=0, font=dict(size=15)) if title else None)
    fig.update_xaxes(gridcolor="#EEF2F7", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig
