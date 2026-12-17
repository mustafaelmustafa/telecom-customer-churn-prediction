"""Telekom Müşteri Kaybı (Churn) Tahmin Sistemi - Streamlit arayüzü.

Arayüz yalnızca Flask REST API'nin döndürdüğü verileri kullanır. API ise
tüm verileri PostgreSQL'den okur ve yeni tahminleri tekrar PostgreSQL'e
yazar. Geçmiş test sonuçları ile yeni müşteri tahminleri ayrı tutulur.
"""

from __future__ import annotations

import html
import os
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st


# =============================================================================
# 1. Uygulama ayarları
# =============================================================================

st.set_page_config(
    page_title="Churn Tahmin Sistemi",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000/api").rstrip("/")
MODEL_NAMES = ["Logistic Regression", "Random Forest"]

PAGES = {
    "overview": "Genel bakış",
    "predict": "Yeni müşteri tahmini",
    "risk": "Riskli müşteriler",
    "register": "Tahmin kayıtları",
    "evaluation": "Model değerlendirme",
    "database": "Veritabanı ve veri akışı",
}

# Renk sistemi: tek bir ana renk (indigo), ikinci model için turkuaz,
# risk seviyeleri için yeşil / turuncu / kırmızı.
COLORS = {
    "primary": "#4f46e5",
    "teal": "#0d9488",
    "ink": "#0f172a",
    "muted": "#64748b",
    "line": "#e2e8f0",
    "high": "#e11d48",
    "medium": "#f59e0b",
    "low": "#10b981",
}
MODEL_COLORS = [COLORS["primary"], COLORS["teal"]]

st.session_state.setdefault("last_prediction", None)
st.session_state.setdefault("page", "overview")


# =============================================================================
# 2. Flask API istemcisi
# =============================================================================

class APIError(RuntimeError):
    """Flask API'den geçerli bir yanıt alınamadığında kullanılır."""


def _error_message(response: requests.Response | None, fallback: str) -> str:
    if response is not None:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                message = payload.get("message") or payload.get("description")
                if message:
                    return str(message)
        except (ValueError, requests.RequestException):
            pass
        if response.text:
            return response.text[:500]
    return fallback


def api_get(endpoint: str, params: dict[str, Any] | None = None) -> Any:
    try:
        response = requests.get(f"{API_URL}/{endpoint.lstrip('/')}", params=params, timeout=25)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise APIError(_error_message(getattr(exc, "response", None), str(exc))) from exc


def api_post(endpoint: str, payload: dict[str, Any]) -> Any:
    try:
        response = requests.post(f"{API_URL}/{endpoint.lstrip('/')}", json=payload, timeout=35)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise APIError(_error_message(getattr(exc, "response", None), str(exc))) from exc


@st.cache_data(ttl=60, show_spinner=False)
def get_health() -> dict[str, Any]:
    return api_get("health")


@st.cache_data(ttl=60, show_spinner=False)
def get_models() -> list[dict[str, Any]]:
    return api_get("models")


@st.cache_data(ttl=30, show_spinner=False)
def get_summary(model_name: str) -> dict[str, Any]:
    return api_get("models/summary", {"model_name": model_name})


@st.cache_data(ttl=30, show_spinner=False)
def get_high_risk(model_name: str, minimum_probability: float, limit: int) -> list[dict[str, Any]]:
    return api_get(
        "customers/high-risk",
        {"model_name": model_name, "min_probability": minimum_probability, "limit": limit},
    )


@st.cache_data(ttl=15, show_spinner=False)
def get_high_risk_stats(model_name: str, minimum_probability: float) -> dict[str, Any]:
    return api_get(
        "customers/high-risk/summary",
        {"model_name": model_name, "min_probability": minimum_probability},
    )


@st.cache_data(ttl=20, show_spinner=False)
def get_history(model_name: str, limit: int) -> list[dict[str, Any]]:
    return api_get("predictions/history", {"model_name": model_name, "limit": limit})


@st.cache_data(ttl=30, show_spinner=False)
def get_database_overview() -> dict[str, Any]:
    return api_get("database/overview")


@st.cache_data(ttl=60, show_spinner=False)
def get_benchmark() -> dict[str, Any]:
    return api_get("benchmark")


# =============================================================================
# 3. Görsel tasarım (CSS)
# =============================================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #f5f7fb;
        --card: #ffffff;
        --ink: #0f172a;
        --muted: #64748b;
        --line: #e2e8f0;
        --primary: #4f46e5;
        --primary-soft: #eef2ff;
        --teal: #0d9488;
        --high: #e11d48;
        --medium: #f59e0b;
        --low: #10b981;
        --radius: 16px;
        --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.06);
    }

    html, body, .stApp, [class*="css"], button, input, textarea, select {
        font-family: "Inter", "Segoe UI", system-ui, sans-serif !important;
    }
    .stApp { background: var(--bg); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1400px; padding: 2.6rem 2.4rem 3rem !important; }
    footer, #MainMenu { visibility: hidden; }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
    /* Menü: sade metin bağlantıları, seçili sayfanın solunda ince çizgi */
    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        width: 100%; justify-content: flex-start; padding: .45rem .7rem; margin: 0;
        border: none; border-left: 3px solid transparent; border-radius: 0;
        background: transparent; color: #475569; min-height: 0;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button p { font-size: .93rem; font-weight: 500; }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover { color: var(--ink); background: #f8fafc; }
    [data-testid="stSidebar"] [class*="st-key-nav_"] { margin-bottom: -.6rem; }
    .side-label {
        color: #94a3b8; font-size: .7rem; font-weight: 700; letter-spacing: .12em;
        text-transform: uppercase; margin: 1.1rem 0 .45rem .2rem;
    }
    .brand { display: flex; align-items: center; gap: .7rem; padding: .3rem .2rem 1rem; }
    .brand-logo {
        width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
        background: linear-gradient(135deg, #4f46e5, #0d9488); color: #fff; font-size: .85rem; font-weight: 800;
    }
    .brand-name { font-weight: 800; font-size: 1.05rem; color: var(--ink); line-height: 1.1; }
    .brand-sub { font-size: .75rem; color: var(--muted); }
    .status-box {
        border: 1px solid var(--line); border-radius: 12px; padding: .7rem .8rem;
        font-size: .82rem; color: #334155; background: #f8fafc;
    }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
           background: var(--low); margin-right: .45rem; box-shadow: 0 0 0 3px #d1fae5; }

    /* ---------- Page header ---------- */
    .page-kicker { color: var(--primary); font-size: .78rem; font-weight: 700;
                   letter-spacing: .12em; text-transform: uppercase; }
    .page-title { font-size: 2rem; font-weight: 800; letter-spacing: -.03em;
                  color: var(--ink); margin: .2rem 0 .35rem; line-height: 1.15; }
    .page-sub { color: var(--muted); font-size: 1rem; max-width: 900px; margin: 0 0 1.4rem; line-height: 1.55; }

    /* ---------- Hero ---------- */
    .hero {
        border-radius: 20px; padding: 1.8rem 2rem; color: #fff; margin-bottom: 1.4rem;
        background: radial-gradient(circle at 85% 15%, rgba(255,255,255,.18), transparent 40%),
                    linear-gradient(120deg, #312e81 0%, #4f46e5 50%, #0d9488 100%);
        box-shadow: 0 12px 32px rgba(79,70,229,.25);
    }
    .hero-top { display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
    .hero-title { font-size: 1.55rem; font-weight: 800; letter-spacing: -.02em; }
    .hero-text { opacity: .88; font-size: .95rem; margin-top: .3rem; max-width: 620px; line-height: 1.5; }
    .hero-badge { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
                  border-radius: 999px; padding: .35rem .85rem; font-size: .8rem; font-weight: 600;
                  height: fit-content; white-space: nowrap; }
    .hero-stats { display: flex; gap: 2.4rem; margin-top: 1.3rem; flex-wrap: wrap; }
    .hero-stat-value { font-size: 2rem; font-weight: 800; letter-spacing: -.03em; line-height: 1; }
    .hero-stat-label { font-size: .78rem; opacity: .85; margin-top: .3rem; }

    /* ---------- Cards ---------- */
    .kpi {
        background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
        padding: 1.05rem 1.15rem; box-shadow: var(--shadow); height: 100%; min-height: 128px;
    }
    .kpi-head { display: flex; align-items: center; gap: .55rem; }
    .kpi-icon { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-size: 1rem; }
    .kpi-label { color: var(--muted); font-size: .84rem; font-weight: 600; }
    .kpi-value { color: var(--ink); font-size: 1.85rem; font-weight: 800; letter-spacing: -.03em; margin-top: .55rem; }
    .kpi-note { color: #94a3b8; font-size: .76rem; margin-top: .15rem; line-height: 1.4; }

    .section { display: flex; justify-content: space-between; align-items: baseline;
               margin: 1.8rem 0 .8rem; gap: 1rem; }
    .section-title { font-size: 1.15rem; font-weight: 750; color: var(--ink); }
    .section-note { font-size: .82rem; color: var(--muted); }

    div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > .card-marker),
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--card); border: 1px solid var(--line) !important;
        border-radius: var(--radius) !important; box-shadow: var(--shadow);
    }
    .card-title { font-weight: 700; color: var(--ink); font-size: 1rem; }
    .card-note { color: var(--muted); font-size: .84rem; margin: .15rem 0 .6rem; line-height: 1.5; }

    .pill { display: inline-block; padding: .25rem .7rem; border-radius: 999px;
            font-size: .75rem; font-weight: 700; letter-spacing: .02em; }
    .pill-high { background: #ffe4e6; color: #be123c; }
    .pill-medium { background: #fef3c7; color: #b45309; }
    .pill-low { background: #d1fae5; color: #047857; }
    .pill-info { background: var(--primary-soft); color: var(--primary); }

    .note {
        background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 12px;
        padding: .75rem .95rem; color: #475569; font-size: .84rem; line-height: 1.55;
    }

    /* Pipeline steps */
    .steps { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: .7rem; }
    .step { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
            padding: .9rem; box-shadow: var(--shadow); position: relative; }
    .step-no { width: 28px; height: 28px; border-radius: 8px; background: var(--primary-soft);
               color: var(--primary); font-weight: 800; display: grid; place-items: center; font-size: .85rem; }
    .step-title { font-weight: 700; font-size: .9rem; margin-top: .55rem; color: var(--ink); }
    .step-text { color: var(--muted); font-size: .78rem; margin-top: .25rem; line-height: 1.45; }
    .step.db .step-no { background: #ccfbf1; color: var(--teal); }

    .table-card { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
                  padding: .95rem 1rem; box-shadow: var(--shadow); min-height: 118px; }
    .table-name { font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 700;
                  color: var(--primary); font-size: .9rem; }
    .table-desc { color: var(--muted); font-size: .8rem; margin-top: .2rem; }
    .table-rows { font-size: 1.5rem; font-weight: 800; margin-top: .5rem; color: var(--ink); }

    /* Result card */
    .verdict { border-radius: var(--radius); padding: 1.3rem 1.4rem; height: 100%;
               border: 1px solid var(--line); background: var(--card); box-shadow: var(--shadow); }
    .verdict-title { font-size: 1.35rem; font-weight: 800; margin: .5rem 0 .3rem; }
    .verdict-text { color: #475569; font-size: .9rem; line-height: 1.55; }

    /* Widgets */
    label, [data-testid="stWidgetLabel"] p { font-weight: 600 !important; color: #334155 !important; }
    [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {
        border-radius: 10px !important; background: #ffffff !important;
    }
    .stButton button, [data-testid="stFormSubmitButton"] button, .stDownloadButton button {
        border-radius: 10px; font-weight: 650; min-height: 2.6rem;
    }
    [data-testid="stFormSubmitButton"] button, button[data-testid="stBaseButton-primary"] {
        background: var(--primary) !important; border-color: var(--primary) !important; color: #fff !important;
    }
    [data-testid="stFormSubmitButton"] button:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: #4338ca !important; border-color: #4338ca !important;
    }
    [data-testid="stForm"] { background: var(--card); border: 1px solid var(--line) !important;
                             border-radius: var(--radius); box-shadow: var(--shadow); padding: 1.4rem 1.5rem; }
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--line); }

    @media (max-width: 1100px) { .steps { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 700px) {
        .block-container { padding: 1.5rem 1rem 2rem !important; }
        .steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .page-title { font-size: 1.6rem; }
        .hero-stats { gap: 1.4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 4. Yardımcı görsel bileşenler
# =============================================================================

def esc(value: Any) -> str:
    return html.escape(str(value))


def pct(value: Any) -> str:
    return f"{float(value) * 100:.1f}%"


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-kicker">{esc(kicker)}</div>'
        f'<div class="page-title">{esc(title)}</div>'
        f'<p class="page-sub">{esc(subtitle)}</p>',
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="section"><span class="section-title">{esc(title)}</span>'
        f'<span class="section-note">{esc(note)}</span></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, note: str = "", icon: str = "•", tint: str = "#eef2ff") -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-head">'
        f'<div class="kpi-icon" style="background:{tint}">{icon}</div>'
        f'<div class="kpi-label">{esc(label)}</div></div>'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-note">{esc(note) if note else "&nbsp;"}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple]) -> None:
    for col, item in zip(st.columns(len(items), gap="medium"), items):
        with col:
            kpi(*item)


def card_header(title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="card-title">{esc(title)}</div>'
        + (f'<div class="card-note">{esc(note)}</div>' if note else ""),
        unsafe_allow_html=True,
    )


RISK_TR = {"High": "Yüksek risk", "Medium": "Orta risk", "Low": "Düşük risk"}


def risk_pill(level: str) -> str:
    css = {"High": "pill-high", "Medium": "pill-medium", "Low": "pill-low"}.get(level, "pill-info")
    return f'<span class="pill {css}">{esc(RISK_TR.get(level, level))}</span>'


def risk_color(probability: float) -> str:
    if probability >= 0.70:
        return COLORS["high"]
    if probability >= 0.40:
        return COLORS["medium"]
    return COLORS["low"]


def note(text_value: str) -> None:
    st.markdown(f'<div class="note">{text_value}</div>', unsafe_allow_html=True)


def chart_base(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(stroke=None)
        .configure_axis(labelColor="#475569", titleColor="#475569", gridColor="#eef2f7",
                        domain=False, tickSize=0, labelFont="Inter", titleFont="Inter")
        .configure_legend(labelColor="#334155", labelFont="Inter", title=None, orient="bottom")
    )


def gauge_chart(probability: float) -> alt.Chart:
    """Donut-style gauge that shows the churn probability."""
    value = max(0.0, min(1.0, probability))
    frame = pd.DataFrame({"part": ["value", "rest"], "amount": [value, 1 - value]})
    ring = alt.Chart(frame).mark_arc(innerRadius=78, outerRadius=100, cornerRadius=6).encode(
        theta=alt.Theta("amount:Q", stack=True),
        order=alt.Order("part:N", sort="descending"),
        color=alt.Color("part:N", scale=alt.Scale(domain=["value", "rest"],
                        range=[risk_color(value), "#eef2f7"]), legend=None),
    )
    label = alt.Chart(pd.DataFrame({"t": [f"{value * 100:.1f}%"]})).mark_text(
        fontSize=30, fontWeight=800, color=COLORS["ink"], font="Inter", dy=-6
    ).encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["churn olasılığı"]})).mark_text(
        fontSize=12, color=COLORS["muted"], font="Inter", dy=20
    ).encode(text="t:N")
    return alt.layer(ring, label, sub).properties(height=230).configure_view(stroke=None)


def comparison_chart(models_data: list[dict[str, Any]]) -> alt.Chart:
    fields_ = [("Accuracy", "accuracy"), ("Precision", "precision_score"),
               ("Recall", "recall_score"), ("F1-score", "f1_score")]
    rows = [
        {"Model": m["algorithm_name"], "Metrik": label, "Skor": round(float(m[key]) * 100, 1)}
        for m in models_data for label, key in fields_
    ]
    frame = pd.DataFrame(rows)
    order = [label for label, _ in fields_]
    base = alt.Chart(frame).encode(
        x=alt.X("Metrik:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, labelFontWeight=600)),
        xOffset=alt.XOffset("Model:N", sort=MODEL_NAMES),
        y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 105]), title="Skor (%)"),
    )
    bars = base.mark_bar(size=34, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        color=alt.Color("Model:N", scale=alt.Scale(domain=MODEL_NAMES, range=MODEL_COLORS)),
        tooltip=["Model:N", "Metrik:N", alt.Tooltip("Skor:Q", format=".1f")],
    )
    labels = base.mark_text(dy=-9, fontSize=11, fontWeight=700, color="#334155").encode(
        text=alt.Text("Skor:Q", format=".1f")
    )
    return chart_base(alt.layer(bars, labels).properties(height=330))


def confusion_chart(summary: dict[str, Any]) -> alt.Chart:
    """Confusion matrix as a colored grid (easier to read than a table)."""
    cells = [
        ("Gerçek: Kalan (No)", "Tahmin: No", summary["true_negative_count"], "Doğru negatif"),
        ("Gerçek: Kalan (No)", "Tahmin: Yes", summary["false_positive_count"], "Yanlış alarm"),
        ("Gerçek: Ayrılan (Yes)", "Tahmin: No", summary["false_negative_count"], "Kaçırılan"),
        ("Gerçek: Ayrılan (Yes)", "Tahmin: Yes", summary["true_positive_count"], "Doğru pozitif"),
    ]
    frame = pd.DataFrame(cells, columns=["Gerçek", "Tahmin", "Sayı", "Tür"])
    frame["Doğru"] = frame["Tür"].str.startswith("Doğru")
    base = alt.Chart(frame).encode(
        x=alt.X("Tahmin:N", title=None, axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=12, labelFontWeight=600)),
        y=alt.Y("Gerçek:N", title=None, sort=["Gerçek: Kalan (No)", "Gerçek: Ayrılan (Yes)"],
                axis=alt.Axis(labelFontSize=12, labelFontWeight=600, labelLimit=200)),
    )
    rect = base.mark_rect(cornerRadius=10, stroke="#ffffff", strokeWidth=6).encode(
        color=alt.Color("Doğru:N", scale=alt.Scale(domain=[True, False], range=["#c7d2fe", "#fecdd3"]), legend=None),
        tooltip=["Gerçek:N", "Tahmin:N", "Tür:N", "Sayı:Q"],
    )
    count = base.mark_text(fontSize=26, fontWeight=800, color=COLORS["ink"], dy=-8).encode(text="Sayı:Q")
    kind = base.mark_text(fontSize=11, color="#475569", dy=16).encode(text="Tür:N")
    return chart_base(alt.layer(rect, count, kind).properties(height=260))


def actual_vs_predicted_chart(summary: dict[str, Any]) -> alt.Chart:
    total = int(summary["prediction_count"])
    actual_yes = int(summary["actual_churn_count"])
    predicted_yes = int(summary["predicted_churn_count"])
    frame = pd.DataFrame([
        {"Sınıf": "Kalan (No)", "Kaynak": "Gerçek etiket", "Müşteri": total - actual_yes},
        {"Sınıf": "Kalan (No)", "Kaynak": "Model tahmini", "Müşteri": total - predicted_yes},
        {"Sınıf": "Ayrılan (Yes)", "Kaynak": "Gerçek etiket", "Müşteri": actual_yes},
        {"Sınıf": "Ayrılan (Yes)", "Kaynak": "Model tahmini", "Müşteri": predicted_yes},
    ])
    base = alt.Chart(frame).encode(
        y=alt.Y("Sınıf:N", title=None, sort=["Kalan (No)", "Ayrılan (Yes)"],
                axis=alt.Axis(labelFontSize=13, labelFontWeight=600)),
        yOffset=alt.YOffset("Kaynak:N", sort=["Gerçek etiket", "Model tahmini"]),
        x=alt.X("Müşteri:Q", title="Müşteri sayısı", scale=alt.Scale(domain=[0, total * 1.15])),
    )
    bars = base.mark_bar(size=22, cornerRadiusEnd=6).encode(
        color=alt.Color("Kaynak:N", scale=alt.Scale(domain=["Gerçek etiket", "Model tahmini"],
                        range=["#94a3b8", COLORS["primary"]])),
        tooltip=["Sınıf:N", "Kaynak:N", alt.Tooltip("Müşteri:Q", format=",")],
    )
    labels = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=700, color="#334155").encode(
        text=alt.Text("Müşteri:Q", format=",")
    )
    return chart_base(alt.layer(bars, labels).properties(height=240))


def probability_column(label: str = "Churn olasılığı") -> Any:
    return st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")


# =============================================================================
# 5. API'den sistem durumunu ve model sonuçlarını yükle
# =============================================================================

try:
    health = get_health()
    models_data = get_models()
except APIError as exc:
    st.error("Arayüz Flask API'ye bağlanamıyor.")
    st.code(str(exc))
    st.info("Docker Compose uygulamasını başlatın, ardından sayfayı yenileyin.")
    st.stop()

if not models_data:
    st.warning("PostgreSQL'de henüz model sonucu yok. Önce `python train_models.py` çalıştırın.")
    st.stop()


# =============================================================================
# 6. Kenar çubuğu
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">TC</div><div>'
        '<div class="brand-name">ChurnScope</div>'
        '<div class="brand-sub">Telekom müşteri kaybı tahmini</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Menü</div>', unsafe_allow_html=True)
    def go_to(key: str) -> None:
        st.session_state.page = key

    for key, label in PAGES.items():
        st.button(label, key=f"nav_{key}", type="tertiary", on_click=go_to, args=(key,))
    page_key = st.session_state.page
    st.markdown(
        f'<style>[data-testid="stSidebar"] .st-key-nav_{page_key} button {{'
        'border-left-color: var(--primary); color: var(--primary); background: var(--primary-soft); }'
        f'[data-testid="stSidebar"] .st-key-nav_{page_key} button p {{ font-weight: 700; }}</style>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Model</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("Model", MODEL_NAMES, label_visibility="collapsed", key="model")

    st.markdown('<div class="side-label">Sistem durumu</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-box"><span class="dot"></span>API ve veritabanı bağlı<br>'
        f'<span style="color:#64748b">PostgreSQL: <b>{esc(health.get("database", "-"))}</b></span></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("Verileri yenile", width="stretch"):
        st.cache_data.clear()
        st.rerun()

# Model değişirse eski tahmin sonucunu gizle.
last = st.session_state.last_prediction
if last and last.get("model_name") != selected_model:
    st.session_state.last_prediction = None


# =============================================================================
# SAYFA 1 — Genel bakış
# =============================================================================

if page_key == "overview":
    try:
        summary = get_summary(selected_model)
    except APIError as exc:
        st.error(f"Model özeti yüklenemedi: {exc}")
        st.stop()

    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-top">
            <div>
              <div class="hero-title">Müşteri kaybı (churn) panosu</div>
              <div class="hero-text">Veriler PostgreSQL'den SQL ile çekilir, model tarafından tahmin edilir
              ve sonuçlar tekrar veritabanına kaydedilir. Aşağıdaki değerler seçili modelin test seti sonuçlarıdır.</div>
            </div>
            <div class="hero-badge">🤖 {esc(selected_model)} · çalıştırma #{int(summary["model_run_id"])}</div>
          </div>
          <div class="hero-stats">
            <div><div class="hero-stat-value">{pct(summary["accuracy"])}</div><div class="hero-stat-label">Accuracy</div></div>
            <div><div class="hero-stat-value">{pct(summary["recall_score"])}</div><div class="hero-stat-label">Recall</div></div>
            <div><div class="hero-stat-value">{pct(summary["f1_score"])}</div><div class="hero-stat-label">F1-score</div></div>
            <div><div class="hero-stat-value">{int(summary["testing_rows"]):,}</div><div class="hero-stat-label">Test müşterisi</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test_share = round(100 * int(summary["testing_rows"]) / (int(summary["training_rows"]) + int(summary["testing_rows"])))
    kpi_row([
        ("Toplam test müşterisi", f'{int(summary["prediction_count"]):,}', f"Modelin hiç görmediği %{test_share}'lik veri", "👥", "#eef2ff"),
        ("Gerçekte ayrılan", f'{int(summary["actual_churn_count"]):,}', "Test setindeki gerçek Churn = Yes", "🚪", "#fee2e2"),
        ("Model 'ayrılacak' dedi", f'{int(summary["predicted_churn_count"]):,}', "Modelin Yes tahmini", "🔮", "#fef3c7"),
        ("Precision", pct(summary["precision_score"]), "Alarmların ne kadarı doğru", "🎯", "#d1fae5"),
    ])

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        section("Gerçek ve tahmin edilen sınıflar", "Aynı test seti")
        with st.container(border=True):
            st.altair_chart(actual_vs_predicted_chart(summary), width="stretch", theme=None)
    with right:
        section("Karışıklık matrisi", "Satır: gerçek · Sütun: tahmin")
        with st.container(border=True):
            st.altair_chart(confusion_chart(summary), width="stretch", theme=None)

    section("İki modelin karşılaştırması", f"Aynı %{100 - test_share} / %{test_share} stratified ayrım")
    with st.container(border=True):
        st.altair_chart(comparison_chart(models_data), width="stretch", theme=None)

    section("En yüksek churn olasılığı olan 5 müşteri", "Test seti · olasılık ≥ %70")
    try:
        top = get_high_risk(selected_model, 0.70, 5)
    except APIError as exc:
        st.warning(f"Liste yüklenemedi: {exc}")
        top = []
    if top:
        frame = pd.DataFrame(top)
        frame["prob"] = (pd.to_numeric(frame["churn_probability"]) * 100).round(1)
        st.dataframe(
            frame[["customer_id", "contract_type", "tenure_months", "monthly_charges", "prob", "actual_churn"]],
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": "Müşteri ID",
                "contract_type": "Sözleşme",
                "tenure_months": "Süre (ay)",
                "monthly_charges": st.column_config.NumberColumn("Aylık ücret", format="$%.2f"),
                "prob": probability_column(),
                "actual_churn": "Gerçek etiket",
            },
        )
    else:
        st.info("Bu model için olasılığı %70 ve üzeri olan test müşterisi yok.")


# =============================================================================
# SAYFA 2 — Yeni müşteri tahmini
# =============================================================================

elif page_key == "predict":
    page_header(
        "Tahmin",
        "Yeni müşteri için churn tahmini",
        "Müşteri bilgilerini girin. Seçili model ayrılma olasılığını hesaplar ve sonuç "
        "PostgreSQL'deki live_customer_predictions tablosuna kaydedilir.",
    )

    with st.form("prediction_form", clear_on_submit=False):
        st.markdown("#### 👤 Müşteri profili")
        c1, c2, c3, c4, c5 = st.columns(5)
        gender = c1.selectbox("Cinsiyet", ["Female", "Male"])
        senior_citizen = c2.selectbox("65 yaş üstü", [0, 1], format_func=lambda v: "Evet" if v else "Hayır")
        partner = c3.selectbox("Partneri var", ["Yes", "No"])
        dependents = c4.selectbox("Bakmakla yükümlü", ["Yes", "No"])
        tenure_months = c5.number_input("Abonelik süresi (ay)", 0, 72, 12, 1)

        st.markdown("#### 📄 Sözleşme ve ödeme")
        c1, c2, c3, c4, c5 = st.columns(5)
        contract_type = c1.selectbox("Sözleşme", ["Month-to-month", "One year", "Two year"])
        paperless_billing = c2.selectbox("Kağıtsız fatura", ["Yes", "No"])
        payment_method = c3.selectbox(
            "Ödeme yöntemi",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = c4.number_input("Aylık ücret ($)", 0.0, 150.0, 70.0, 0.5, format="%.2f")
        total_charges = c5.number_input("Toplam ücret ($)", 0.0, 10000.0, 840.0, 5.0, format="%.2f")

        st.markdown("#### 📶 Hizmetler")
        c1, c2, c3 = st.columns(3)
        phone_service = c1.selectbox("Telefon hizmeti", ["Yes", "No"])
        multiple_lines = c2.selectbox("Çoklu hat", ["Yes", "No", "No phone service"])
        internet_service = c3.selectbox("İnternet", ["DSL", "Fiber optic", "No"])
        opts = ["Yes", "No", "No internet service"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        online_security = c1.selectbox("Online güvenlik", opts)
        online_backup = c2.selectbox("Online yedek", opts)
        device_protection = c3.selectbox("Cihaz koruma", opts)
        tech_support = c4.selectbox("Teknik destek", opts)
        streaming_tv = c5.selectbox("TV yayını", opts)
        streaming_movies = c6.selectbox("Film yayını", opts)

        submitted = st.form_submit_button("Tahmin et ve veritabanına kaydet", type="primary", width="stretch")

    if submitted:
        # Tutarsız seçimleri düzelt (ör. internet yoksa ek hizmet de olamaz).
        if phone_service == "No":
            multiple_lines = "No phone service"
        elif multiple_lines == "No phone service":
            multiple_lines = "No"
        extras = [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]
        if internet_service == "No":
            extras = ["No internet service"] * 6
        else:
            extras = ["No" if v == "No internet service" else v for v in extras]
        (online_security, online_backup, device_protection,
         tech_support, streaming_tv, streaming_movies) = extras

        payload = {
            "model_name": selected_model,
            "gender": gender,
            "senior_citizen": int(senior_citizen),
            "partner": partner,
            "dependents": dependents,
            "tenure_months": int(tenure_months),
            "contract_type": contract_type,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": float(monthly_charges),
            "total_charges": float(total_charges),
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
        }
        try:
            with st.spinner("Model tahmin yapıyor..."):
                st.session_state.last_prediction = api_post("predict", payload)
            st.cache_data.clear()
        except APIError as exc:
            st.session_state.last_prediction = None
            st.error(f"Tahmin yapılamadı: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        probability = float(result["churn_probability"])
        level = str(result["risk_level"])
        will_leave = result["predicted_churn"] == "Yes"
        section("Sonuç", f'Kayıt #{int(result["prediction_id"])} PostgreSQL\'e kaydedildi')
        g, v = st.columns([1, 1.6], gap="large")
        with g:
            with st.container(border=True):
                st.altair_chart(gauge_chart(probability), width="stretch", theme=None)
        with v:
            title = "Bu müşteri ayrılabilir" if will_leave else "Bu müşteri büyük olasılıkla kalır"
            advice = (
                "Model bu profili ayrılma riski taşıyan müşterilere benzetiyor. "
                "Sözleşme süresi, ödeme yöntemi ve ek hizmetler gözden geçirilebilir."
                if will_leave else
                "Model bu profili hizmette kalan müşterilere benzetiyor."
            )
            st.markdown(
                f'<div class="verdict">{risk_pill(level)}'
                f'<div class="verdict-title" style="color:{risk_color(probability)}">{title}</div>'
                f'<div class="verdict-text">{advice}</div>'
                f'<div class="verdict-text" style="margin-top:.9rem;color:#64748b;font-size:.82rem">'
                f'Model: <b>{esc(result["model_name"])}</b> · Model çalıştırma: <b>#{int(result["model_run_id"])}</b> · '
                f'Risk eşikleri: Yüksek ≥ %70, Orta ≥ %40, Düşük &lt; %40</div></div>',
                unsafe_allow_html=True,
            )
        st.write("")
        note("Bu sonuç geçmiş veriye dayanan bir model tahminidir; müşterinin gelecekteki davranışını garanti etmez.")


# =============================================================================
# SAYFA 3 — Riskli müşteriler
# =============================================================================

elif page_key == "risk":
    page_header(
        "Risk analizi",
        "Riskli müşteriler",
        "Test setindeki müşterileri churn olasılığına göre filtreleyin. Liste en yüksek olasılıktan başlar.",
    )
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    minimum = c1.slider("En düşük churn olasılığı (%)", 0, 100, 70, 5)
    limit = c2.selectbox("Gösterilecek satır", [10, 20, 50, 100], index=3)
    threshold = minimum / 100

    try:
        stats = get_high_risk_stats(selected_model, threshold)
        rows = get_high_risk(selected_model, threshold, limit)
    except APIError as exc:
        st.error(f"Veriler alınamadı: {exc}")
        st.stop()

    matching = int(stats.get("matching_count", 0))
    total = int(stats.get("test_prediction_count", 0))
    kpi_row([
        ("Filtreye uyan", f"{matching:,}", f"Olasılık ≥ %{minimum}", "🔎", "#eef2ff"),
        ("Yüksek riskli", f'{int(stats.get("high_risk_count", 0)):,}', "Olasılık ≥ %70", "🔥", "#ffe4e6"),
        ("Test setindeki payı", f"{(matching / total * 100) if total else 0:.1f}%", f"{total:,} müşteri içinde", "📈", "#d1fae5"),
    ])
    st.write("")

    frame = pd.DataFrame(rows)
    if frame.empty:
        st.info(f"{selected_model} için olasılığı %{minimum} ve üzeri olan müşteri yok.")
    else:
        frame["prob"] = (pd.to_numeric(frame["churn_probability"]) * 100).round(1)
        shown = frame[["customer_id", "gender", "tenure_months", "contract_type",
                       "monthly_charges", "prob", "predicted_churn", "actual_churn"]]
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            height=min(38 * len(shown) + 40, 560),
            column_config={
                "customer_id": "Müşteri ID",
                "gender": "Cinsiyet",
                "tenure_months": "Süre (ay)",
                "contract_type": "Sözleşme",
                "monthly_charges": st.column_config.NumberColumn("Aylık ücret", format="$%.2f"),
                "prob": probability_column(),
                "predicted_churn": "Tahmin",
                "actual_churn": "Gerçek etiket",
            },
        )
        if matching > len(frame):
            st.caption(f"{matching:,} müşteriden en yüksek {len(frame):,} tanesi gösteriliyor.")
        st.download_button(
            "⬇️  Listeyi CSV olarak indir",
            shown.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"riskli_musteriler_{minimum}.csv",
            mime="text/csv",
        )
    note("Bu liste modelin eğitimde görmediği test setinden gelir; gerçek etiket yalnızca karşılaştırma içindir.")


# =============================================================================
# SAYFA 4 — Tahmin kayıtları
# =============================================================================

elif page_key == "register":
    page_header(
        "Kayıtlar",
        "Kaydedilen tahminler",
        "Arayüzden yapılan her tahmin PostgreSQL'deki live_customer_predictions tablosuna yazılır. "
        "Bu sayfa o tabloyu okur.",
    )
    c1, c2 = st.columns([1, 1])
    model_filter = c1.selectbox("Model", ["All"] + MODEL_NAMES, format_func=lambda v: "Tümü" if v == "All" else v)
    limit = c2.selectbox("Kayıt sayısı", [10, 20, 50, 100], index=3)

    try:
        history = pd.DataFrame(get_history(model_filter, limit))
    except APIError as exc:
        st.error(f"Kayıtlar alınamadı: {exc}")
        st.stop()

    if history.empty:
        st.info("Henüz kayıt yok. 'Yeni müşteri tahmini' sayfasından ilk tahmini yapın.")
    else:
        counts = history["risk_level"].value_counts()
        kpi_row([
            ("Kayıt", f"{len(history):,}", "Seçili filtreye göre", "🗂️", "#eef2ff"),
            ("Yüksek risk", f'{int(counts.get("High", 0)):,}', "≥ %70", "🔴", "#ffe4e6"),
            ("Orta risk", f'{int(counts.get("Medium", 0)):,}', "%40 – %70", "🟠", "#fef3c7"),
            ("Düşük risk", f'{int(counts.get("Low", 0)):,}', "< %40", "🟢", "#d1fae5"),
        ])
        st.write("")
        history["prob"] = (pd.to_numeric(history["churn_probability"]) * 100).round(1)
        history["time"] = (
            pd.to_datetime(history["created_at"], utc=True, errors="coerce")
            .dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M")
        )
        history["risk"] = history["risk_level"].map(RISK_TR)
        shown = history[["prediction_id", "time", "model_name", "prob", "risk",
                         "contract_type", "monthly_charges", "tenure_months"]]
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            column_config={
                "prediction_id": "Kayıt ID",
                "time": "Tarih (İstanbul)",
                "model_name": "Model",
                "prob": probability_column(),
                "risk": "Risk",
                "contract_type": "Sözleşme",
                "monthly_charges": st.column_config.NumberColumn("Aylık ücret", format="$%.2f"),
                "tenure_months": "Süre (ay)",
            },
        )
        st.download_button(
            "⬇️  Kayıtları CSV olarak indir",
            shown.to_csv(index=False).encode("utf-8-sig"),
            file_name="tahmin_kayitlari.csv",
            mime="text/csv",
        )


# =============================================================================
# SAYFA 5 — Model değerlendirme
# =============================================================================

elif page_key == "evaluation":
    page_header(
        "Performans",
        "Model değerlendirme",
        "Logistic Regression ve Random Forest aynı eğitim / test ayrımıyla eğitildi. "
        "Metrikler model_runs tablosundan okunur.",
    )
    table = pd.DataFrame([
        {
            "Model": m["algorithm_name"],
            "Accuracy": float(m["accuracy"]) * 100,
            "Precision": float(m["precision_score"]) * 100,
            "Recall": float(m["recall_score"]) * 100,
            "F1-score": float(m["f1_score"]) * 100,
            "Eğitim süresi (sn)": m.get("training_seconds"),
            "Eğitim / Test": f'{int(m["training_rows"]):,} / {int(m["testing_rows"]):,}',
        }
        for m in models_data
    ])
    percent = st.column_config.NumberColumn(format="%.2f%%")
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": percent, "Precision": percent, "Recall": percent, "F1-score": percent,
            "Eğitim süresi (sn)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    section("Metrik karşılaştırması", "Yüzde olarak")
    with st.container(border=True):
        st.altair_chart(comparison_chart(models_data), width="stretch", theme=None)

    try:
        summary = get_summary(selected_model)
    except APIError as exc:
        st.error(f"Model özeti yüklenemedi: {exc}")
        st.stop()

    section("Hatalar", selected_model)
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        with st.container(border=True):
            card_header("Karışıklık matrisi", "Mor: doğru tahmin · Pembe: hatalı tahmin")
            st.altair_chart(confusion_chart(summary), width="stretch", theme=None)
    with c2:
        kpi("Yanlış alarm (False positive)", f'{int(summary["false_positive_count"]):,}',
            "Ayrılacak dendi ama kaldı", "⚠️", "#fef3c7")
        st.write("")
        kpi("Kaçırılan (False negative)", f'{int(summary["false_negative_count"]):,}',
            "Ayrıldı ama model fark etmedi", "🚨", "#ffe4e6")

    section("Metrikler ne anlatıyor?")
    explain = [
        ("Accuracy", "Tüm tahminlerin yüzde kaçı doğru."),
        ("Precision", "'Ayrılacak' denen müşterilerin yüzde kaçı gerçekten ayrıldı."),
        ("Recall", "Gerçekten ayrılan müşterilerin yüzde kaçını model yakaladı."),
        ("F1-score", "Precision ve recall'un dengeli ortalaması."),
    ]
    for col, (title, body) in zip(st.columns(4, gap="medium"), explain):
        with col:
            with st.container(border=True):
                card_header(title, body)
    st.write("")
    note("Churn sınıfı az olduğu için (yaklaşık %27) yalnızca accuracy yanıltıcı olabilir. "
         "Bu yüzden recall ve F1-score de raporlanır; iki modelde de class_weight='balanced' kullanıldı.")


# =============================================================================
# SAYFA 6 — Veritabanı ve veri akışı
# =============================================================================

elif page_key == "database":
    page_header(
        "Mimari",
        "Veritabanı ve veri akışı",
        "Veri ile model arasındaki iki yönlü akış: veri PostgreSQL'den okunur, "
        "sonuçlar tekrar PostgreSQL'e yazılır.",
    )

    steps = [
        ("1", "Veri saklama", "Kaggle verisi 3 normalize tabloya aktarıldı.", True),
        ("2", "SQL ile çekme", "JOIN sorgusu ile tek tabloya birleştirilir.", True),
        ("3", "Ön işleme", "Eksik değer temizliği, StandardScaler, One-Hot.", False),
        ("4", "Algoritma", "Logistic Regression ve Random Forest.", False),
        ("5", "Eğitim ve test", "Stratified eğitim / test ayrımı, 4 metrik.", False),
        ("6", "Sonuçları geri yazma", "model_runs, churn_predictions, live_customer_predictions.", True),
    ]
    st.markdown(
        '<div class="steps">' + "".join(
            f'<div class="step{" db" if is_db else ""}"><div class="step-no">{no}</div>'
            f'<div class="step-title">{esc(t)}</div><div class="step-text">{esc(d)}</div></div>'
            for no, t, d, is_db in steps
        ) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Turkuaz adımlar veritabanında, mor adımlar Python / scikit-learn tarafında gerçekleşir.")

    try:
        overview = get_database_overview()
    except APIError as exc:
        st.error(f"Veritabanı yapısı okunamadı: {exc}")
        st.stop()

    section("Tablolar", "Satır sayıları canlı olarak PostgreSQL'den okunur")
    tables = overview.get("tables", [])
    for start in range(0, len(tables), 3):
        for col, t in zip(st.columns(3, gap="medium"), tables[start:start + 3]):
            with col:
                st.markdown(
                    f'<div class="table-card"><div class="table-name">{esc(t["table_name"])}</div>'
                    f'<div class="table-desc">{esc(t["description"])} · {len(t["columns"])} sütun</div>'
                    f'<div class="table-rows">{int(t["row_count"]):,} <span style="font-size:.8rem;'
                    f'color:#64748b;font-weight:500">satır</span></div></div>',
                    unsafe_allow_html=True,
                )
                with st.expander("Sütunlar"):
                    st.dataframe(
                        pd.DataFrame(t["columns"]).rename(columns={"name": "Sütun", "type": "Tip"}),
                        width="stretch", hide_index=True,
                    )
        st.write("")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        section("Modelin kullandığı SQL sorgusu", "sql/training_query.sql")
        st.code(overview.get("training_query", ""), language="sql")
    with right:
        section("İndeksler", "pg_indexes")
        indexes = pd.DataFrame(overview.get("indexes", []))
        if not indexes.empty:
            st.dataframe(
                indexes[["tablename", "indexname"]].rename(columns={"tablename": "Tablo", "indexname": "İndeks"}),
                width="stretch", hide_index=True, height=420,
            )

    section("Veri yapısının işlem süresine etkisi", "benchmark_data_structure.py")
    try:
        bench = get_benchmark()
    except APIError:
        bench = {"available": False}
    if not bench.get("available"):
        note("Henüz ölçüm yok. Ölçümü görmek için <code>python benchmark_data_structure.py</code> çalıştırın.")
    else:
        rows = [
            {"Yapı": name, "Ortalama süre (ms)": r["median_fetch_ms"], "PostgreSQL çalışma (ms)": r["db_execution_ms"]}
            for name, r in bench["timing"].items()
        ]
        frame = pd.DataFrame(rows)
        c1, c2 = st.columns([1.2, 1], gap="large")
        with c1:
            with st.container(border=True):
                chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=6, size=26, color=COLORS["primary"]).encode(
                    y=alt.Y("Yapı:N", title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
                    x=alt.X("PostgreSQL çalışma (ms):Q", title="PostgreSQL çalışma süresi (ms)"),
                    tooltip=list(frame.columns),
                )
                st.altair_chart(chart_base(chart.properties(height=200)), width="stretch", theme=None)
        with c2:
            st.dataframe(frame, width="stretch", hide_index=True)
            acc = bench.get("accuracy", {})
            same = len({str(v) for v in acc.values()}) == 1 if acc else False
            note(
                f"Her sorgu {bench.get('repeats', '?')} kez çalıştırıldı. JOIN, veritabanında daha fazla iş "
                "gerektirir; ancak 7.043 satırda fark milisaniye düzeyindedir. "
                + ("Model doğruluğu iki yapıda da aynıdır, çünkü model aynı değerleri görür." if same else "")
            )


# =============================================================================
# Alt bilgi
# =============================================================================

st.markdown(
    '<div style="margin-top:2.5rem;padding-top:1rem;border-top:1px solid #e2e8f0;display:flex;'
    'justify-content:space-between;flex-wrap:wrap;gap:.5rem;color:#94a3b8;font-size:.8rem">'
    "<span>ChurnScope · Telekom müşteri kaybı tahmin sistemi</span>"
    "<span>PostgreSQL · Flask REST API · scikit-learn · Streamlit · Docker</span></div>",
    unsafe_allow_html=True,
)
