"""Telecom Customer Churn Prediction System - Streamlit frontend.

The UI intentionally uses only values returned by the Flask API. Historical
hold-out metrics and newly submitted predictions are shown as separate data
sets to avoid mixing evaluation results with live assessments.
"""

from __future__ import annotations

import html
import os
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st


# -----------------------------------------------------------------------------
# Application configuration
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Telecom Customer Churn Prediction System",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000/api").rstrip("/")
MODEL_NAMES = ["Logistic Regression", "Random Forest"]
PAGE_NAMES = [
    "Overview",
    "New customer assessment",
    "At-risk customers",
    "Prediction register",
    "Model evaluation",
]

st.session_state.setdefault("last_prediction", None)
st.session_state.setdefault("last_prediction_model", None)


# -----------------------------------------------------------------------------
# Flask API client
# -----------------------------------------------------------------------------

class APIError(RuntimeError):
    """Raised when the frontend cannot retrieve a valid response from Flask."""


def _request_error_message(response: requests.Response | None, fallback: str) -> str:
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
        response = requests.get(
            f"{API_URL}/{endpoint.lstrip('/')}",
            params=params,
            timeout=25,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        raise APIError(_request_error_message(response, str(exc))) from exc


def api_post(endpoint: str, payload: dict[str, Any]) -> Any:
    try:
        response = requests.post(
            f"{API_URL}/{endpoint.lstrip('/')}",
            json=payload,
            timeout=35,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        raise APIError(_request_error_message(response, str(exc))) from exc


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
def get_high_risk(
    model_name: str,
    minimum_probability: float,
    limit: int,
) -> list[dict[str, Any]]:
    return api_get(
        "customers/high-risk",
        {
            "model_name": model_name,
            "min_probability": minimum_probability,
            "limit": limit,
        },
    )


@st.cache_data(ttl=15, show_spinner=False)
def get_high_risk_stats(model_name: str, minimum_probability: float) -> dict[str, Any]:
    """Return full-test-set counts without the table display limit."""
    return api_get(
        "customers/high-risk/summary",
        {"model_name": model_name, "min_probability": minimum_probability},
    )


@st.cache_data(ttl=20, show_spinner=False)
def get_history(model_name: str, limit: int) -> list[dict[str, Any]]:
    return api_get(
        "predictions/history",
        {"model_name": model_name, "limit": limit},
    )


# -----------------------------------------------------------------------------
# Visual system: restrained navy, teal, warm amber, white and soft grey.
# -----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --navy: #102d46;
        --navy-light: #1b4963;
        --teal: #16877f;
        --teal-pale: #e7f3f1;
        --ink: #1d2b38;
        --muted: #687887;
        --line: #e1e7ec;
        --canvas: #f3f6f8;
        --white: #ffffff;
        --amber: #c28a35;
        --red: #b64f4c;
        --green: #287a60;
    }

    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }

    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(243,246,248,.98); }
    [data-testid="stAppViewContainer"] > .main { background: var(--canvas); }
    [data-testid="stMarkdownContainer"] { overflow: visible !important; }
    .block-container {
        max-width: 1540px;
        /* Streamlit keeps a fixed toolbar above the page.  Leave enough room
           so the brand card is never drawn underneath it. */
        padding-top: 3.35rem !important;
        padding-bottom: 2.5rem;
        padding-left: 2.1rem;
        padding-right: 2.1rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--navy);
        border-right: 1px solid #25435b;
    }
    [data-testid="stSidebar"] > div:first-child { background: var(--navy); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #c2d1dc !important;
    }
    [data-testid="stSidebar"] hr { border-color: #345168; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #dbe5ed !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: .24rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: .47rem .58rem;
        border-radius: 7px;
        color: #e6eef4 !important;
        transition: background .15s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: #e6eef4 !important;
        font-size: .91rem;
        font-weight: 550;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label {
        color: #dbe5ed !important;
    }

    /* Make all select controls readable, including the dark sidebar. */
    [data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #d4dde5 !important;
        border-radius: 7px !important;
        min-height: 2.55rem;
    }
    [data-baseweb="select"] [role="combobox"],
    [data-baseweb="select"] [role="combobox"] div,
    [data-baseweb="select"] [role="combobox"] span,
    [data-baseweb="select"] input {
        color: #203344 !important;
        -webkit-text-fill-color: #203344 !important;
    }
    [data-baseweb="select"] svg { fill: #526577 !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #f7f9fb !important;
    }
    [data-testid="stSidebar"] .stButton button {
        background: #214c67;
        color: #ffffff;
        border: 1px solid #3b6984;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background: #2b607d;
        color: #ffffff;
        border-color: #80b9b1;
    }

    /* Header and section hierarchy */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        padding: .35rem 0 1rem 0;
        margin-bottom: 1.1rem;
        border-bottom: 1px solid var(--line);
    }
    .topbar-brand {
        display: flex;
        align-items: center;
        gap: .9rem;
        background: #ffffff;
        border: 1px solid #dbe4ea;
        border-radius: 11px;
        padding: 1.02rem 1.2rem;
        min-height: 86px;
        margin-top: .25rem;
        box-sizing: border-box;
        overflow: visible !important;
        box-shadow: 0 2px 8px rgba(16,45,70,.045);
    }
    .brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 42px;
        height: 42px;
        border-radius: 10px;
        background: #e4eff4;
        color: var(--navy);
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: -.04em;
    }
    .topbar-title {
        color: #102d46 !important;
        opacity: 1 !important;
        display: block;
        font-size: 1.22rem;
        line-height: 1.48 !important;
        padding: .08rem 0 .12rem;
        margin: 0;
        font-weight: 820;
        letter-spacing: -.025em;
        overflow: visible !important;
    }
    .topbar-subtitle {
        color: #526777 !important;
        opacity: 1 !important;
        font-size: .88rem;
        line-height: 1.45;
        margin-top: .18rem;
        overflow: visible !important;
    }
    .page-kicker {
        color: #08766f !important;
        opacity: 1 !important;
        font-size: .78rem;
        font-weight: 750;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .page-title {
        color: #102d46 !important;
        opacity: 1 !important;
        font-weight: 820;
        font-size: 2.18rem;
        line-height: 1.18;
        letter-spacing: -.045em;
        margin: 0 0 .35rem 0;
    }
    .page-subtitle {
        color: #4d6272 !important;
        opacity: 1 !important;
        font-size: 1.02rem;
        line-height: 1.5;
        margin: 0;
        max-width: 1040px;
    }
    .page-head {
        padding: .15rem 0 1.1rem 0;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--line);
    }
    .status-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: .6rem;
        margin: .2rem 0 1.25rem 0;
        color: var(--muted);
        font-size: .78rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        padding: .27rem .6rem;
        border-radius: 5px;
        font-size: .68rem;
        font-weight: 750;
        letter-spacing: .035em;
    }
    .status-good { color: #21664f; background: #e5f2ec; }
    .status-warn { color: #91651f; background: #fbf1df; }
    .status-high { color: #984542; background: #f8e9e8; }

    /* Cards and panels */
    .metric-card {
        background: var(--white);
        border: 1px solid var(--line);
        border-top: 3px solid var(--teal);
        border-radius: 10px;
        padding: .95rem 1rem .9rem;
        min-height: 116px;
        box-shadow: 0 2px 8px rgba(16,45,70,.035);
    }
    .metric-label { color: #536878 !important; font-size: .88rem; font-weight: 700; }
    .metric-value {
        color: #102d46 !important;
        font-size: 2.02rem;
        font-weight: 780;
        letter-spacing: -.045em;
        line-height: 1.2;
        margin-top: .3rem;
    }
    .metric-note { color: #657887 !important; font-size: .78rem; margin-top: .42rem; line-height: 1.42; }
    .section-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 1rem;
        margin: 1.35rem 0 .72rem 0;
        padding-bottom: .5rem;
        border-bottom: 1px solid var(--line);
    }
    .section-title { color: #102d46 !important; font-size: 1.13rem; font-weight: 800; }
    .section-note { color: #617583 !important; font-size: .82rem; }
    .panel {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 1rem 1.05rem;
        box-shadow: 0 2px 8px rgba(16,45,70,.025);
    }
    .panel-title { color: #102d46 !important; font-size: 1.05rem; font-weight: 780; margin-bottom: .25rem; }
    .panel-note { color: #4f6474 !important; font-size: .88rem; line-height: 1.5; margin-bottom: .85rem; }
    .info-strip {
        border-left: 3px solid var(--teal);
        background: #edf5f5;
        padding: .72rem .9rem;
        border-radius: 0 7px 7px 0;
        color: #365261;
        font-size: .8rem;
        line-height: 1.5;
    }
    .risk-result {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 1.2rem 1.25rem;
    }
    .risk-probability { color: var(--navy); font-size: 2.45rem; font-weight: 800; letter-spacing: -.05em; }
    .risk-label { color: var(--muted); font-size: .76rem; font-weight: 650; }
    .small-muted { color: #536979 !important; font-size: .84rem; line-height: 1.5; }

    /* Streamlit controls */
    h1, h2, h3 { color: #102d46 !important; letter-spacing: -.025em; }
    h1 { font-size: 2.05rem !important; }
    h2 { font-size: 1.55rem !important; }
    h3 { font-size: 1.2rem !important; }
    label, [data-testid="stWidgetLabel"] p { color: #263b4b !important; font-weight: 650; font-size: .94rem; }
    [data-testid="stMarkdownContainer"] p { color: inherit; }
    input, textarea { color: #203344 !important; }
    [data-testid="stNumberInput"] input { background: #ffffff !important; }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 9px;
        overflow: hidden;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: var(--line) !important;
        border-radius: 10px;
        padding: .65rem .8rem;
        box-shadow: 0 2px 8px rgba(16,45,70,.025);
    }
    .stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
        border-radius: 7px;
        font-weight: 650;
        min-height: 2.5rem;
    }
    [data-testid="stFormSubmitButton"] button,
    button[data-testid="stBaseButton-primary"] {
        background: var(--navy-light) !important;
        border-color: var(--navy-light) !important;
        color: #ffffff !important;
    }
    [data-testid="stFormSubmitButton"] button:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background: var(--navy) !important;
        border-color: var(--navy) !important;
        color: #ffffff !important;
    }
    .stProgress > div > div > div > div { background-color: var(--teal); }
    [data-testid="stAlert"] { border-radius: 8px; }
    [data-testid="stDataFrame"] [role="grid"] { font-size: .9rem !important; }
    [data-testid="stDataFrame"] canvas { font-size: 14px !important; }
    [data-testid="stVerticalBlockBorderWrapper"] { padding: .85rem 1rem; }
    .status-row { font-size: .88rem; }
    .status-pill { font-size: .74rem; }
    footer, #MainMenu { visibility: hidden; }

    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .page-title { font-size: 1.8rem; }
        .topbar-title { font-size: 1.02rem; }
        .metric-value { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Reusable display helpers
# -----------------------------------------------------------------------------

def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-head">
            <div class="page-kicker">{html.escape(kicker)}</div>
            <div class="page-title">{html.escape(title)}</div>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="section-row">
            <span class="section-title">{html.escape(title)}</span>
            <span class="section-note">{html.escape(note)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "", accent: str = "#16877f") -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top-color:{accent}">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-note">{html.escape(note) if note else "&nbsp;"}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(level: str) -> str:
    mapping = {
        "High": ("status-high", "HIGH RISK"),
        "Medium": ("status-warn", "MEDIUM RISK"),
        "Low": ("status-good", "LOW RISK"),
    }
    css_class, label = mapping.get(level, ("status-warn", str(level).upper()))
    return f'<span class="status-pill {css_class}">{html.escape(label)}</span>'


def confusion_matrix_frame(summary: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            [summary["true_negative_count"], summary["false_positive_count"]],
            [summary["false_negative_count"], summary["true_positive_count"]],
        ],
        index=["Actual: No churn", "Actual: Churn"],
        columns=["Predicted: No", "Predicted: Yes"],
    )


def model_comparison_chart(models_data: list[dict[str, Any]]) -> alt.Chart:
    """Compare model metrics as grouped vertical bars with readable labels."""
    rows: list[dict[str, Any]] = []
    metric_fields = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision_score"),
        ("Recall", "recall_score"),
        ("F1-score", "f1_score"),
    ]
    for model in models_data:
        for metric_name, field in metric_fields:
            rows.append({
                "Model": model["algorithm_name"],
                "Metric": metric_name,
                "Score": round(float(model[field]) * 100, 2),
            })

    frame = pd.DataFrame(rows)
    metric_order = ["Accuracy", "Precision", "Recall", "F1-score"]
    base = alt.Chart(frame)
    bars = base.mark_bar(size=31, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(
            "Metric:N",
            sort=metric_order,
            axis=alt.Axis(
                title=None,
                labelAngle=0,
                labelFontSize=13,
                labelFontWeight=600,
                labelColor="#30495b",
                labelPadding=10,
                domain=False,
                tickSize=0,
            ),
        ),
        xOffset=alt.XOffset("Model:N", sort=MODEL_NAMES),
        y=alt.Y(
            "Score:Q",
            scale=alt.Scale(domain=[0, 108]),
            axis=alt.Axis(
                title="Score (%)",
                values=[0, 20, 40, 60, 80, 100],
                labelFontSize=12,
                titleFontSize=13,
                labelColor="#526879",
                titleColor="#304a5c",
                gridColor="#e8eef2",
            ),
        ),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(domain=MODEL_NAMES, range=["#1b4963", "#16877f"]),
            legend=alt.Legend(
                orient="bottom", title=None, labelFontSize=13,
                labelColor="#344f60", symbolSize=150, padding=12,
            ),
        ),
        tooltip=[
            alt.Tooltip("Model:N", title="Model"),
            alt.Tooltip("Metric:N", title="Metric"),
            alt.Tooltip("Score:Q", title="Score", format=".2f"),
        ],
    )
    labels = base.mark_text(
        dy=-8, fontSize=11, fontWeight=700, color="#263d4e"
    ).encode(
        x=alt.X("Metric:N", sort=metric_order),
        xOffset=alt.XOffset("Model:N", sort=MODEL_NAMES),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 108])),
        text=alt.Text("Score:Q", format=".1f"),
    )
    return (
        alt.layer(bars, labels)
        .properties(height=340, padding={"left": 10, "right": 16, "top": 18, "bottom": 8})
        .configure_view(stroke=None)
        .configure_axis(domain=False, tickSize=0)
    )


def actual_vs_predicted_chart(summary: dict[str, Any]) -> alt.Chart:
    """Show the actual and predicted class counts without a hard-to-read donut."""
    total = int(summary["prediction_count"])
    predicted_yes = int(summary["predicted_churn_count"])
    actual_yes = int(summary["actual_churn_count"])
    frame = pd.DataFrame([
        {"Class": "No churn", "Source": "Historical actual", "Customers": total - actual_yes},
        {"Class": "No churn", "Source": "Model prediction", "Customers": total - predicted_yes},
        {"Class": "Churn", "Source": "Historical actual", "Customers": actual_yes},
        {"Class": "Churn", "Source": "Model prediction", "Customers": predicted_yes},
    ])
    base = alt.Chart(frame)
    bars = base.mark_bar(size=23, cornerRadiusEnd=4).encode(
        y=alt.Y(
            "Class:N", sort=["No churn", "Churn"],
            axis=alt.Axis(title=None, labelFontSize=14, labelFontWeight=700, labelColor="#263d4e", labelPadding=12),
        ),
        yOffset=alt.YOffset("Source:N", sort=["Historical actual", "Model prediction"]),
        x=alt.X(
            "Customers:Q",
            scale=alt.Scale(domain=[0, total * 1.17]),
            axis=alt.Axis(title="Customers", labelFontSize=12, titleFontSize=13, gridColor="#e8eef2", labelColor="#526879"),
        ),
        color=alt.Color(
            "Source:N",
            scale=alt.Scale(domain=["Historical actual", "Model prediction"], range=["#1b4963", "#d09a42"]),
            legend=alt.Legend(orient="bottom", title=None, labelFontSize=12, labelColor="#344f60", symbolSize=140),
        ),
        tooltip=["Class:N", "Source:N", alt.Tooltip("Customers:Q", format=",")],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=7, fontSize=12, fontWeight=700, color="#263d4e").encode(
        y=alt.Y("Class:N", sort=["No churn", "Churn"]),
        yOffset=alt.YOffset("Source:N", sort=["Historical actual", "Model prediction"]),
        x=alt.X("Customers:Q", scale=alt.Scale(domain=[0, total * 1.17])),
        text=alt.Text("Customers:Q", format=","),
    )
    return (
        alt.layer(bars, labels)
        .properties(height=230, padding={"left": 8, "right": 22, "top": 12, "bottom": 6})
        .configure_view(stroke=None)
        .configure_axis(domain=False, tickSize=0)
    )


def format_probability(value: Any) -> float:
    return round(float(value) * 100, 2)


def render_footer() -> None:
    st.markdown(
        """
        <div style="border-top:1px solid #e1e7ec;margin-top:2rem;padding-top:.85rem;display:flex;justify-content:space-between;gap:.8rem;flex-wrap:wrap">
            <span class="small-muted">Telecom Customer Churn Prediction System</span>
            <span class="small-muted">PostgreSQL · Flask REST API · Scikit-learn · Streamlit · Docker</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Load real backend status and evaluation runs
# -----------------------------------------------------------------------------

try:
    health = get_health()
    models_data = get_models()
    if not models_data:
        st.error("No model evaluation records are available in PostgreSQL.")
        st.stop()
except APIError as exc:
    st.error("The dashboard cannot connect to the Flask API.")
    st.code(str(exc))
    st.info("Start the Docker Compose application, then refresh this page.")
    st.stop()


# -----------------------------------------------------------------------------
# Sidebar navigation and model selection
# -----------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="padding:.55rem 0 1rem 0">
            <div style="font-size:1.5rem;font-weight:820;letter-spacing:.055em;color:#ffffff">TELCO<span style="color:#69b9ad">.</span></div>
            <div style="font-size:.68rem;letter-spacing:.14em;color:#b9cbd7;margin-top:.1rem">CUSTOMER INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='color:#8fa8b9;font-size:.67rem;font-weight:750;letter-spacing:.14em;margin:.3rem 0 .55rem'>WORKSPACE</div>", unsafe_allow_html=True)
    selected_page = st.radio(
        "Navigation",
        PAGE_NAMES,
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.divider()
    st.markdown("<div style='color:#8fa8b9;font-size:.67rem;font-weight:750;letter-spacing:.14em;margin:.2rem 0 .55rem'>MODEL CONFIGURATION</div>", unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Evaluation model",
        MODEL_NAMES,
        label_visibility="collapsed",
        key="selected_model",
    )

    st.divider()
    st.markdown("<div style='color:#8fa8b9;font-size:.67rem;font-weight:750;letter-spacing:.14em;margin:.2rem 0 .55rem'>SYSTEM STATUS</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#dce9ef;font-size:.82rem;margin:.2rem 0'>● API connected</div>"
        f"<div style='color:#c2d1dc;font-size:.78rem'>Database: {html.escape(str(health.get('database', 'PostgreSQL')))}</div>",
        unsafe_allow_html=True,
    )
    if st.button("Refresh dashboard", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown(
        """
        <div style="margin-top:1.35rem;padding-top:.9rem;border-top:1px solid #345168">
            <div style="color:#8fa8b9;font-size:.65rem;letter-spacing:.1em">PROJECT</div>
            <div style="color:#d9e4eb;font-size:.75rem;line-height:1.45;margin-top:.3rem">Telecom Customer Churn<br>Prediction System</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Clear a prior result if the selected model changes.
if st.session_state.last_prediction_model not in (None, selected_model):
    st.session_state.last_prediction = None
st.session_state.last_prediction_model = selected_model


# -----------------------------------------------------------------------------
# Main top bar shared by all pages
# -----------------------------------------------------------------------------

brand_left, brand_right = st.columns([4, 1.35], vertical_alignment="center")
with brand_left:
    st.markdown(
        """
        <div class="topbar-brand">
            <div class="brand-mark">TC</div>
            <div>
                <div class="topbar-title">Telecom Customer Churn Prediction System</div>
                <div class="topbar-subtitle">Customer retention analytics and machine-learning assessment</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with brand_right:
    st.markdown(
        '<div style="text-align:right;padding:.8rem .2rem"><span class="status-pill status-good">● DATABASE CONNECTED</span></div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# -----------------------------------------------------------------------------

if selected_page == "Overview":
    try:
        summary = get_summary(selected_model)
    except APIError as exc:
        st.error(f"Could not load the selected model summary: {exc}")
        st.stop()

    page_header(
        "DASHBOARD / OVERVIEW",
        "Customer churn overview",
        "A clear summary of the selected model, its test-set results and the customers it classifies as likely to leave.",
    )
    st.markdown(
        f'<div class="status-row"><span class="status-pill status-good">EVALUATION READY</span>'
        f'<span>Selected model: <b>{html.escape(selected_model)}</b></span>'
        f'<span>Model run: <b>#{int(summary["model_run_id"])}</b></span>'
        f'<span>Test set: <b>{int(summary["testing_rows"]):,} records</b></span></div>',
        unsafe_allow_html=True,
    )

    section_heading("Evaluation snapshot", "Historical held-out test set")
    kpi_cols = st.columns(4, gap="medium")
    kpi_values = [
        ("Test customers", f'{int(summary["prediction_count"]):,}', "Customers in the test set", "#1b4963"),
        ("Predicted churn", f'{int(summary["predicted_churn_count"]):,}', "Classified by the selected model as Yes", "#c28a35"),
        ("Actual churn", f'{int(summary["actual_churn_count"]):,}', "Historical test labels marked Yes", "#16877f"),
        ("Accuracy", f'{float(summary["accuracy"]) * 100:.2f}%', "Correct classifications across the test set", "#1b4963"),
    ]
    for col, item in zip(kpi_cols, kpi_values):
        with col:
            metric_card(*item)

    section_heading("Model quality", "Positive class: Churn = Yes")
    quality_cols = st.columns(4, gap="medium")
    quality_values = [
        ("Precision", f'{float(summary["precision_score"]) * 100:.2f}%', "How many churn alerts were correct", "#16877f"),
        ("Recall", f'{float(summary["recall_score"]) * 100:.2f}%', "How many actual churn cases were detected", "#1b4963"),
        ("F1-score", f'{float(summary["f1_score"]) * 100:.2f}%', "Balance between precision and recall", "#c28a35"),
        ("Training records", f'{int(summary["training_rows"]):,}', "Records used to fit this model", "#1b4963"),
    ]
    for col, item in zip(quality_cols, quality_values):
        with col:
            metric_card(*item)

    left, right = st.columns([1.08, 1], gap="large")
    with left:
        section_heading("Actual vs predicted customers", "Class counts on the same test set")
        with st.container(border=True):
            st.markdown('<div class="panel-note">Compare the historical churn labels with the classes predicted by the selected model.</div>', unsafe_allow_html=True)
            st.altair_chart(actual_vs_predicted_chart(summary), use_container_width=True, theme=None)
    with right:
        section_heading("Confusion matrix", "Actual labels compared with predictions")
        with st.container(border=True):
            st.markdown('<div class="panel-note">Rows show the actual class. Columns show the model prediction.</div>', unsafe_allow_html=True)
            matrix = confusion_matrix_frame(summary)
            st.dataframe(matrix, use_container_width=True)
            st.markdown(
                '<div class="small-muted">False positive: an alert for a customer who did not churn. False negative: a customer who churned but was missed.</div>',
                unsafe_allow_html=True,
            )

    section_heading("Compare the trained models", "Same training and test split")
    with st.container(border=True):
        st.markdown('<div class="panel-note">Each grouped pair compares Accuracy, Precision, Recall and F1-score for the two models.</div>', unsafe_allow_html=True)
        st.altair_chart(model_comparison_chart(models_data), use_container_width=True, theme=None)
    st.markdown(
        '<div class="info-strip" style="margin-top:1rem">These metrics describe performance on the historical held-out test set. They are evaluation results, not live churn rates or proof that a retention action will prevent a customer from leaving.</div>',
        unsafe_allow_html=True,
    )

    section_heading("Highest churn scores", "Top 5 customers in the historical test set · probability ≥ 70%")
    try:
        top_customers = get_high_risk(selected_model, 0.70, 5)
    except APIError as exc:
        st.warning(f"The high-risk preview could not be loaded: {exc}")
        top_customers = []

    if top_customers:
        top_frame = pd.DataFrame(top_customers)
        top_frame["Churn probability (%)"] = (pd.to_numeric(top_frame["churn_probability"]) * 100).round(2)
        top_frame = top_frame.rename(
            columns={
                "customer_id": "Customer ID",
                "contract_type": "Contract",
                "tenure_months": "Tenure (months)",
                "monthly_charges": "Monthly charges (USD)",
                "actual_churn": "Historical label",
            }
        )
        top_columns = [
            "Customer ID", "Contract", "Tenure (months)",
            "Monthly charges (USD)", "Churn probability (%)", "Historical label",
        ]
        st.dataframe(
            top_frame[top_columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Churn probability (%)": st.column_config.ProgressColumn(
                    "Churn probability (%)", min_value=0, max_value=100, format="%.2f%%"
                ),
                "Monthly charges (USD)": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
    else:
        st.info("No customers in the test set meet the 70% probability threshold for this model.")
    st.markdown(
        '<div class="small-muted">This preview uses the historical test predictions so the actual churn label can be compared with the model output. It is not a live customer list.</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# PAGE 2 — NEW CUSTOMER ASSESSMENT
# -----------------------------------------------------------------------------

elif selected_page == "New customer assessment":
    page_header(
        "CUSTOMER ASSESSMENT / NEW RECORD",
        "Assess a customer",
        "Enter the customer's profile, contract and services. The selected trained model estimates churn probability and saves the result in PostgreSQL.",
    )
    st.markdown(
        f'<div class="status-row"><span class="status-pill status-good">MODEL READY</span><span>Model used for this assessment: <b>{html.escape(selected_model)}</b></span><span>No record is saved until you submit the form.</span></div>',
        unsafe_allow_html=True,
    )

    with st.form("customer_prediction_form", clear_on_submit=False):
        section_heading("1. Customer profile", "Basic information")
        p1, p2, p3 = st.columns(3)
        with p1:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with p2:
            senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda value: "Yes" if value else "No")
        with p3:
            tenure_months = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1, help="How long the customer has been subscribed. The dataset uses months from 0 to 72.")
        p4, p5 = st.columns(2)
        with p4:
            partner = st.selectbox("Has partner", ["Yes", "No"])
        with p5:
            dependents = st.selectbox("Has dependents", ["Yes", "No"])

        section_heading("2. Subscription and billing", "Contract and payment details")
        s1, s2, s3 = st.columns(3)
        with s1:
            contract_type = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        with s2:
            paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        with s3:
            payment_method = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
        b1, b2 = st.columns(2)
        with b1:
            monthly_charges = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=150.0, value=70.0, step=0.5, format="%.2f")
        with b2:
            total_charges = st.number_input("Total charges to date (USD)", min_value=0.0, max_value=10000.0, value=840.0, step=5.0, format="%.2f", help="Accumulated customer charges. This is different from the monthly bill.")

        section_heading("3. Telecom services", "Choose the services included in the subscription")
        v1, v2, v3 = st.columns(3)
        with v1:
            phone_service = st.selectbox("Phone service", ["Yes", "No"])
        with v2:
            multiple_lines = st.selectbox(
                "Multiple lines",
                ["Yes", "No"] if phone_service == "Yes" else ["No phone service"],
            )
        with v3:
            internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

        internet_options = ["No internet service"] if internet_service == "No" else ["Yes", "No"]
        i1, i2, i3 = st.columns(3)
        with i1:
            online_security = st.selectbox("Online security", internet_options)
            online_backup = st.selectbox("Online backup", internet_options)
        with i2:
            device_protection = st.selectbox("Device protection", internet_options)
            tech_support = st.selectbox("Tech support", internet_options)
        with i3:
            streaming_tv = st.selectbox("Streaming TV", internet_options)
            streaming_movies = st.selectbox("Streaming movies", internet_options)

        st.markdown(
            '<div class="small-muted" style="margin:.4rem 0 .8rem">Check the customer details before submitting. The prediction will be written to the prediction register.</div>',
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button("Run churn assessment", type="primary", use_container_width=True)

    if submitted:
        st.session_state.last_prediction = None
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
            with st.spinner("Sending the customer profile to the prediction API..."):
                prediction_result = api_post("predict", payload)
            st.session_state.last_prediction = prediction_result
            st.session_state.last_prediction_model = selected_model
            st.cache_data.clear()
            st.success("Prediction completed and saved to PostgreSQL.")
        except APIError as exc:
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result and result.get("model_name") == selected_model:
        section_heading("Assessment result", f'Prediction ID #{result["prediction_id"]}')
        probability = float(result["churn_probability"])
        risk_level = str(result["risk_level"])
        result_cols = st.columns([1.1, 1, 1], gap="medium")
        with result_cols[0]:
            st.markdown(
                f'<div class="risk-result"><div class="risk-label">Estimated churn probability</div><div class="risk-probability">{probability * 100:.2f}%</div></div>',
                unsafe_allow_html=True,
            )
            st.progress(min(max(probability, 0.0), 1.0))
        with result_cols[1]:
            metric_card("Model prediction", str(result["predicted_churn"]), "Yes means the model predicts churn", "#c28a35" if result["predicted_churn"] == "Yes" else "#16877f")
        with result_cols[2]:
            st.markdown(
                f'<div class="metric-card" style="border-top-color:#c28a35"><div class="metric-label">Risk level</div><div style="margin-top:.65rem">{status_pill(risk_level)}</div><div class="metric-note">High ≥ 70% · Medium ≥ 40% · Low &lt; 40%</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div class="small-muted" style="margin-top:.55rem">Model: <b>{html.escape(str(result["model_name"]))}</b> · Model run: <b>{int(result["model_run_id"])}</b> · Saved prediction ID: <b>{int(result["prediction_id"])}</b></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-strip" style="margin-top:.75rem">This result is a model estimate based on the supplied customer profile and historical training data. It is not a guarantee of future customer behaviour.</div>',
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# PAGE 3 — AT-RISK CUSTOMERS (historical test-set records)
# -----------------------------------------------------------------------------

elif selected_page == "At-risk customers":
    page_header(
        "CUSTOMER PORTFOLIO / RISK REVIEW",
        "At-risk customers",
        "Filter historical test customers by churn probability. The table is sorted from highest to lowest probability.",
    )
    controls = st.columns([1.15, 1, 2.2], vertical_alignment="bottom")
    with controls[0]:
        minimum_risk = st.slider("Minimum churn probability", 0, 100, 70, 5, key="risk_probability_filter")
    with controls[1]:
        row_limit = st.selectbox("Rows to display", [10, 20, 50, 100], index=3, key="risk_rows_limit")
    with controls[2]:
        st.markdown(
            '<div class="info-strip">Historical hold-out predictions only. These are not live subscribers, and the historical label is shown for evaluation—not as an input to the prediction.</div>',
            unsafe_allow_html=True,
        )

    threshold = minimum_risk / 100
    try:
        risk_stats = get_high_risk_stats(selected_model, threshold)
        customers = get_high_risk(selected_model, threshold, row_limit)
    except APIError as exc:
        st.error(f"Could not retrieve at-risk customer data: {exc}")
        st.stop()

    customer_df = pd.DataFrame(customers)
    matching_count = int(risk_stats.get("matching_count", 0))
    displayed_count = len(customer_df)
    high_risk_count = int(risk_stats.get("high_risk_count", 0))
    total_test_predictions = int(risk_stats.get("test_prediction_count", 0))

    count_cols = st.columns(4, gap="medium")
    count_cards = [
        ("Matching customers", f"{matching_count:,}", f"Churn probability ≥ {minimum_risk}%", "#1b4963"),
        ("Rows displayed", f"{displayed_count:,}", f"Top {row_limit} rows, highest probability first", "#16877f"),
        ("High risk in test set", f"{high_risk_count:,}", "Fixed definition: probability ≥ 70%", "#b64f4c"),
        ("Test-set predictions", f"{total_test_predictions:,}", f"Selected model: {selected_model}", "#c28a35"),
    ]
    for col, item in zip(count_cols, count_cards):
        with col:
            metric_card(*item)

    if matching_count > displayed_count:
        st.caption(f"Showing the top {displayed_count:,} of {matching_count:,} matching customers. Increase ‘Rows to display’ to see more records.")
    elif matching_count > 0:
        st.caption(f"All {matching_count:,} matching customers are displayed.")

    if customer_df.empty:
        st.info(f"No test-set customers have a churn probability of {minimum_risk}% or higher for {selected_model}.")
    else:
        customer_df["risk_percent"] = (pd.to_numeric(customer_df["churn_probability"]) * 100).round(2)
        display = customer_df.rename(
            columns={
                "customer_id": "Customer ID",
                "gender": "Gender",
                "tenure_months": "Tenure (months)",
                "contract_type": "Contract",
                "monthly_charges": "Monthly charges (USD)",
                "predicted_churn": "Model prediction",
                "risk_percent": "Churn probability (%)",
                "actual_churn": "Historical label",
            }
        )
        columns = [
            "Customer ID", "Gender", "Tenure (months)", "Contract",
            "Monthly charges (USD)", "Churn probability (%)", "Model prediction", "Historical label",
        ]
        st.dataframe(
            display[columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Churn probability (%)": st.column_config.ProgressColumn(
                    "Churn probability (%)", min_value=0, max_value=100, format="%.2f%%"
                ),
                "Monthly charges (USD)": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.download_button(
            "Download filtered customer list",
            display[columns].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"telecom_at_risk_{selected_model.lower().replace(' ', '_')}_{minimum_risk}pct.csv",
            mime="text/csv",
        )


# -----------------------------------------------------------------------------
# PAGE 4 — PREDICTION REGISTER (new submitted profiles)
# -----------------------------------------------------------------------------

elif selected_page == "Prediction register":
    page_header(
        "OPERATIONS / SAVED ASSESSMENTS",
        "Prediction register",
        "Browse customer assessments submitted through this application and saved in PostgreSQL. These records are separate from the historical test set.",
    )
    filters = st.columns([1, 1, 2], vertical_alignment="bottom")
    with filters[0]:
        history_model = st.selectbox("Model filter", ["All"] + MODEL_NAMES, key="history_model_filter")
    with filters[1]:
        history_limit = st.selectbox("Records to retrieve", [10, 20, 50, 100], index=3, key="history_limit")
    with filters[2]:
        st.markdown('<div class="info-strip">Every submission creates a separate saved assessment, even when sample inputs are repeated.</div>', unsafe_allow_html=True)

    try:
        history = get_history(history_model, history_limit)
    except APIError as exc:
        st.error(f"Could not retrieve the prediction register: {exc}")
        st.stop()

    history_df = pd.DataFrame(history)
    if history_df.empty:
        st.info("No saved customer assessments were found. Submit a new customer assessment to create the first record.")
    else:
        history_df["risk_percent"] = (pd.to_numeric(history_df["churn_probability"]) * 100).round(2)
        counts = history_df["risk_level"].value_counts().to_dict()
        summary_cols = st.columns(4)
        summary_items = [
            ("Rows retrieved", len(history_df), "Within the selected display limit", "#1b4963"),
            ("High risk", int(counts.get("High", 0)), "Probability ≥ 70%", "#b64f4c"),
            ("Medium risk", int(counts.get("Medium", 0)), "Probability ≥ 40% and < 70%", "#c28a35"),
            ("Low risk", int(counts.get("Low", 0)), "Probability < 40%", "#287a60"),
        ]
        for col, item in zip(summary_cols, summary_items):
            with col:
                metric_card(item[0], f"{item[1]:,}", item[2], item[3])

        history_df["created_at"] = pd.to_datetime(history_df["created_at"], utc=True, errors="coerce")
        history_df["Created at (Istanbul)"] = history_df["created_at"].dt.tz_convert("Europe/Istanbul").dt.strftime("%Y-%m-%d %H:%M")
        renamed = history_df.rename(
            columns={
                "prediction_id": "Prediction ID",
                "model_name": "Model",
                "predicted_churn": "Predicted churn",
                "risk_level": "Risk level",
                "risk_percent": "Churn probability (%)",
                "contract_type": "Contract",
                "monthly_charges": "Monthly charges (USD)",
                "tenure_months": "Tenure (months)",
            }
        )
        wanted = [
            "Prediction ID", "Created at (Istanbul)", "Model", "Churn probability (%)",
            "Predicted churn", "Risk level", "Contract", "Monthly charges (USD)", "Tenure (months)",
        ]
        visible = [column for column in wanted if column in renamed.columns]
        st.dataframe(
            renamed[visible],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Churn probability (%)": st.column_config.ProgressColumn(
                    "Churn probability (%)", min_value=0, max_value=100, format="%.2f%%"
                ),
                "Monthly charges (USD)": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.download_button(
            "Download prediction register",
            renamed[visible].to_csv(index=False).encode("utf-8-sig"),
            file_name="telecom_prediction_register.csv",
            mime="text/csv",
        )


# -----------------------------------------------------------------------------
# PAGE 5 — MODEL EVALUATION
# -----------------------------------------------------------------------------

elif selected_page == "Model evaluation":
    page_header(
        "MODEL PERFORMANCE / VALIDATION",
        "Model evaluation",
        "Compare Logistic Regression and Random Forest using the recorded held-out test results, then inspect the selected model's classification errors.",
    )

    table_rows = []
    for model in models_data:
        table_rows.append(
            {
                "Model": model["algorithm_name"],
                "Training records": int(model["training_rows"]),
                "Test records": int(model["testing_rows"]),
                "Accuracy (%)": round(float(model["accuracy"]) * 100, 2),
                "Precision (%)": round(float(model["precision_score"]) * 100, 2),
                "Recall (%)": round(float(model["recall_score"]) * 100, 2),
                "F1-score (%)": round(float(model["f1_score"]) * 100, 2),
            }
        )
    comparison_df = pd.DataFrame(table_rows)

    section_heading("Side-by-side results", "Same 80/20 stratified split")
    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Precision (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Recall (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "F1-score (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    section_heading("Metric comparison", "Values are shown as percentages")
    with st.container(border=True):
        st.altair_chart(model_comparison_chart(models_data), use_container_width=True, theme=None)

    try:
        selected_summary = get_summary(selected_model)
    except APIError as exc:
        st.error(f"Could not load the selected model's classification summary: {exc}")
        st.stop()

    section_heading("Classification errors", selected_model)
    matrix = confusion_matrix_frame(selected_summary)
    c1, c2 = st.columns([1.05, 1.3], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Confusion matrix</div><div class="panel-note">Actual labels are the rows; predictions are the columns.</div>', unsafe_allow_html=True)
            st.dataframe(matrix, use_container_width=True)
    with c2:
        metric_card("False positives", f'{int(selected_summary["false_positive_count"]):,}', "Predicted churn, but actual label was No", "#c28a35")
        st.write("")
        metric_card("False negatives", f'{int(selected_summary["false_negative_count"]):,}', "Actual churn, but the model predicted No", "#b64f4c")

    section_heading("What the metrics mean")
    interpretation_cols = st.columns(3)
    interpretations = [
        ("Precision", "Of the customers flagged as likely to churn, how many actually churned in the historical test set?"),
        ("Recall", "Of all customers who actually churned in the test set, how many did the model detect?"),
        ("F1-score", "A single score that balances precision and recall. It is useful when both missed churn and unnecessary alerts matter."),
    ]
    for col, (title, text_value) in zip(interpretation_cols, interpretations):
        with col:
            st.markdown(
                f'<div class="panel"><div class="panel-title">{title}</div><div class="panel-note" style="margin:0">{text_value}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="info-strip" style="margin-top:1rem">The figures above are evaluation metrics from the historical held-out test set. They do not describe future performance unless the model is evaluated on new, unseen data.</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------

render_footer()
