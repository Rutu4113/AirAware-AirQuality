"""
================================================================================
  AirAware — Smart Air Quality Prediction System
  Streamlit Multi-Page App
  Run: streamlit run app.py
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
import warnings
from typing import Optional
from datetime import datetime, timedelta, date

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AirAware — Smart Air Quality",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL PATHS  — edit these if files live elsewhere
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = "aqi_model.pkl"
DATA_PATH    = "city_day.csv"
USERS_FILE   = "users.json"

# ──────────────────────────────────────────────────────────────────────────────
# HARDCODED ADMIN CREDENTIALS
# ──────────────────────────────────────────────────────────────────────────────
ADMIN_USER = "admin"
ADMIN_PASS = "admin123"

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  — dark teal/slate theme, Streamlit-compatible
# ──────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── root variables ── */
:root {
    --bg-dark:    #0d1117;
    --bg-card:    #161b22;
    --bg-card2:   #1c2330;
    --accent:     #00d4aa;
    --accent2:    #0ea5e9;
    --danger:     #f97316;
    --severe:     #ef4444;
    --warn:       #eab308;
    --good:       #22c55e;
    --text:       #e6edf3;
    --muted:      #8b949e;
    --border:     #30363d;
    --radius:     12px;
}

/* ── global ── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: var(--bg-dark) !important;
    color: var(--text) !important;
}

/* ── hide default Streamlit chrome ── */
#MainMenu, footer { visibility: hidden; }
header { background: transparent !important; }
.stDeployButton { display: none; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── metric cards ── */
[data-testid="stMetric"] {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-size: 1.6rem !important; font-weight: 600 !important; }

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* ── inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div > div,
.stNumberInput > div > div > input {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card2);
    border-radius: var(--radius);
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-family: 'Space Grotesk', sans-serif;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #0d1117 !important;
    font-weight: 600 !important;
}

/* ── info / warning / error boxes ── */
.stAlert { border-radius: var(--radius) !important; }

/* ── dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: var(--radius);
}

/* ── section headers ── */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 0.2rem;
    letter-spacing: -0.02em;
}
.section-sub {
    color: var(--muted);
    font-size: 0.9rem;
    margin-bottom: 1.5rem;
}

/* ── card containers ── */
.card {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}

/* ── AQI badge ── */
.aqi-badge {
    display: inline-block;
    padding: 0.35rem 1.1rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
}

/* ── brand header ── */
.brand-bar {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.5rem;
}
.brand-name {
    font-size: 1.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── login card ── */
.login-wrap {
    max-width: 420px;
    margin: 2rem auto;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 2rem;
}
.login-title {
    font-size: 1.7rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 0.3rem;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.login-sub {
    text-align: center;
    color: var(--muted);
    font-size: 0.88rem;
    margin-bottom: 2rem;
}

/* ── scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-dark); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

/* ── divider ── */
hr { border-color: var(--border) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# SECTION 1 — UTILITY FUNCTIONS
# ==============================================================================

def aqi_category(value: float) -> tuple[str, str]:
    """
    Return (category_label, hex_color) for a given AQI value.
    Thresholds follow India's National AQI standard.
    """
    if value <= 50:
        return "Good", "#22c55e"
    elif value <= 100:
        return "Satisfactory", "#84cc16"
    elif value <= 200:
        return "Moderate", "#eab308"
    elif value <= 300:
        return "Poor", "#f97316"
    elif value <= 400:
        return "Very Poor", "#ef4444"
    else:
        return "Severe", "#7c3aed"


def aqi_alert_message(value: float) -> tuple[str, str]:
    """Return (alert_text, streamlit_type) based on AQI."""
    cat, _ = aqi_category(value)
    messages = {
        "Good":        ("Air quality is good. Safe for all activities outdoors.", "success"),
        "Satisfactory":("Air quality is acceptable. Sensitive individuals should be cautious.", "info"),
        "Moderate":    ("Moderate air quality. Reduce prolonged outdoor exertion.", "warning"),
        "Poor":        ("Poor air quality. Limit outdoor activity, especially for children and elderly.", "warning"),
        "Very Poor":   ("Very poor air quality. Avoid outdoor activity. Wear a mask if going out.", "error"),
        "Severe":      ("⚠️ SEVERE health risk! Stay indoors. Close windows and doors.", "error"),
    }
    return messages.get(cat, ("Unknown AQI level.", "info"))


def colored_badge(label: str, color: str) -> str:
    """Return an HTML badge span."""
    text_color = "#0d1117" if color in ("#22c55e", "#84cc16", "#eab308") else "#ffffff"
    return (
        f'<span class="aqi-badge" style="background:{color};color:{text_color}">'
        f'{label}</span>'
    )


# ==============================================================================
# SECTION 2 — USER MANAGEMENT (JSON-backed)
# ==============================================================================

def _load_users() -> dict:
    """Load users from JSON file, creating it if absent."""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_users(users: dict) -> None:
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)


def authenticate(username: str, password: str) -> Optional[str]:
    """
    Returns 'admin', 'user', or None.
    Admin credentials are hardcoded; regular users stored in JSON.
    """
    if username == ADMIN_USER and password == ADMIN_PASS:
        return "admin"
    users = _load_users()
    if username in users and users[username] == password:
        return "user"
    return None


def signup(username: str, password: str) -> tuple[bool, str]:
    """Register a new user. Returns (success, message)."""
    if not username or not password:
        return False, "Username and password cannot be empty."
    if username == ADMIN_USER:
        return False, "That username is reserved."
    users = _load_users()
    if username in users:
        return False, "Username already exists. Please choose another."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    users[username] = password
    _save_users(users)
    return True, "Account created! You can now log in."


# ==============================================================================
# SECTION 3 — DATA & MODEL LOADERS
# ==============================================================================

@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    """Load and preprocess city_day.csv."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)

    pollutants = ["PM2.5","PM10","NO","NO2","NOx","NH3","CO","SO2","O3","Benzene","Toluene","Xylene"]
    for col in pollutants + ["AQI"]:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan

    impute_cols = [c for c in pollutants + ["AQI"] if c in df.columns]
    df[impute_cols] = (
        df.groupby("City")[impute_cols]
          .transform(lambda s: s.ffill().bfill().interpolate(method="linear"))
    )
    return df


@st.cache_resource(show_spinner=False)
def load_model(path: str) -> Optional[dict]:
    """Load pickled model bundle. Returns None if file not found."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ==============================================================================
# SECTION 4 — FORECASTING ENGINE
# ==============================================================================

POLLUTANT_COLS = ["PM2.5","PM10","NO","NO2","NOx","NH3","CO","SO2","O3","Benzene","Toluene","Xylene"]


def build_forecast(
    df: pd.DataFrame,
    model_bundle: dict,
    city: str,
    days: int = 30,
    start_date: Optional[date] = None,
) -> Optional[pd.DataFrame]:
    """
    Recursive forecast for `city` over `days` future dates.
    Uses rolling buffers; each prediction feeds the next step's lag features.
    Returns a DataFrame with columns: Date, Predicted_AQI, Category, Color.
    """
    model       = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    le          = model_bundle["label_encoder"]

    city_hist = df[df["City"] == city].sort_values("Date").copy()
    if city_hist.empty or len(city_hist) < 10:
        return None

    # Encode city
    try:
        city_enc = int(le.transform([city])[0])
    except Exception:
        return None

    BUFFER   = 30
    if start_date is not None:
        last_date = pd.to_datetime(start_date) - timedelta(days=1)
    else:
        last_date = city_hist["Date"].max()

    aqi_buf  = list(city_hist["AQI"].tail(BUFFER))
    pm25_buf = list(city_hist["PM2.5"].tail(BUFFER)) if "PM2.5" in city_hist else [50.0]*BUFFER
    pm10_buf = list(city_hist["PM10"].tail(BUFFER))  if "PM10"  in city_hist else [80.0]*BUFFER

    def buf_lag(buf, n):
        return float(buf[-n]) if len(buf) >= n else float(buf[0])

    def tail_mean(series, n=14):
        vals = series.dropna().tail(n)
        return float(vals.mean()) if len(vals) else 50.0

    # Static pollutant trailing means
    static_means = {}
    for col in POLLUTANT_COLS:
        if col in city_hist.columns and col not in ["PM2.5", "PM10"]:
            static_means[col] = tail_mean(city_hist[col])

    pm25_est = tail_mean(city_hist["PM2.5"] if "PM2.5" in city_hist.columns else pd.Series([50.0]))
    pm10_est = tail_mean(city_hist["PM10"]  if "PM10"  in city_hist.columns else pd.Series([80.0]))

    rows = []
    for step in range(1, days + 1):
        fd    = last_date + timedelta(days=step)
        month = fd.month
        dow   = fd.dayofweek

        feat_map = {
            "PM2.5": pm25_est, "PM10": pm10_est,
            **static_means,
            "Year": fd.year, "Month": month, "Day": fd.day,
            "DayOfWeek": dow, "DayOfYear": fd.dayofyear,
            "WeekOfYear": fd.isocalendar()[1],
            "Month_sin": np.sin(2*np.pi*month/12),
            "Month_cos": np.cos(2*np.pi*month/12),
            "DOW_sin":   np.sin(2*np.pi*dow/7),
            "DOW_cos":   np.cos(2*np.pi*dow/7),
            "City_enc":  city_enc,
            "AQI_lag1": buf_lag(aqi_buf, 1), "AQI_lag2": buf_lag(aqi_buf, 2),
            "AQI_lag3": buf_lag(aqi_buf, 3), "AQI_lag7": buf_lag(aqi_buf, 7),
            "PM25_lag1": buf_lag(pm25_buf, 1), "PM25_lag2": buf_lag(pm25_buf, 2),
            "PM25_lag3": buf_lag(pm25_buf, 3),
            "PM10_lag1": buf_lag(pm10_buf, 1), "PM10_lag2": buf_lag(pm10_buf, 2),
            "AQI_roll7_mean":  float(np.mean(aqi_buf[-7:])),
            "AQI_roll7_std":   float(np.std(aqi_buf[-7:])  if len(aqi_buf)>=2  else 0),
            "AQI_roll14_mean": float(np.mean(aqi_buf[-14:]) if len(aqi_buf)>=7  else np.mean(aqi_buf)),
            "AQI_roll14_std":  float(np.std(aqi_buf[-14:]) if len(aqi_buf)>=2  else 0),
            "PM25_roll7_mean": float(np.mean(pm25_buf[-7:])),
            "PM25_roll7_std":  float(np.std(pm25_buf[-7:]) if len(pm25_buf)>=2 else 0),
            "PM10_roll7_mean": float(np.mean(pm10_buf[-7:])),
            "PM10_roll7_std":  float(np.std(pm10_buf[-7:]) if len(pm10_buf)>=2 else 0),
        }

        row_arr = np.array([feat_map.get(f, 0.0) for f in feature_cols], dtype=float).reshape(1,-1)
        pred    = max(0.0, float(model.predict(row_arr)[0]))
        cat, color = aqi_category(pred)

        rows.append({"Date": fd, "Predicted_AQI": round(pred, 1),
                     "Category": cat, "Color": color})
        aqi_buf.append(pred)
        pm25_buf.append(pm25_est)
        pm10_buf.append(pm10_est)

    return pd.DataFrame(rows)


# ==============================================================================
# SECTION 5 — PLOTLY CHART HELPERS
# ==============================================================================

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Space Grotesk", color="#e6edf3"),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    margin=dict(l=10, r=10, t=40, b=10),
)


def chart_historical_aqi(city_df: pd.DataFrame, city: str) -> go.Figure:
    """Monthly average AQI trend for a city."""
    monthly = (
        city_df.set_index("Date")["AQI"]
               .resample("ME").mean()
               .reset_index()
               .rename(columns={"Date": "Month", "AQI": "Avg_AQI"})
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Month"], y=monthly["Avg_AQI"],
        mode="lines", fill="tozeroy",
        line=dict(color="#00d4aa", width=2),
        fillcolor="rgba(0,212,170,0.10)",
        name="Monthly avg AQI",
    ))
    fig.add_hline(y=100, line_dash="dot", line_color="#eab308",
                  annotation_text="Moderate (100)", annotation_position="top right")
    fig.add_hline(y=200, line_dash="dot", line_color="#ef4444",
                  annotation_text="Poor (200)", annotation_position="top right")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{city} — Historical AQI Trend",
                      height=320)
    return fig


def chart_forecast(forecast_df: pd.DataFrame, city: str) -> go.Figure:
    """Line chart for forecast with AQI threshold zones."""
    fig = go.Figure()
    # Threshold bands
    for y0, y1, col, lbl in [
        (0, 50, "rgba(34,197,94,0.06)", "Good"),
        (50, 100, "rgba(132,204,22,0.06)", "Satisfactory"),
        (100, 200, "rgba(234,179,8,0.06)", "Moderate"),
        (200, 300, "rgba(249,115,22,0.06)", "Poor"),
        (300, 400, "rgba(239,68,68,0.06)", "Very Poor"),
    ]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, line_width=0, annotation_text=lbl,
                      annotation_position="right")

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], y=forecast_df["Predicted_AQI"],
        mode="lines+markers",
        line=dict(color="#0ea5e9", width=2.5),
        marker=dict(size=6, color=forecast_df["Color"]),
        name="Forecast AQI",
        hovertemplate="<b>%{x|%d %b %Y}</b><br>AQI: %{y:.0f}<extra></extra>",
    ))
    # ±15% confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
        y=pd.concat([forecast_df["Predicted_AQI"]*1.15,
                     forecast_df["Predicted_AQI"][::-1]*0.85]),
        fill="toself", fillcolor="rgba(14,165,233,0.08)",
        line=dict(color="rgba(14,165,233,0)"),
        name="±15% band",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{city} — {len(forecast_df)}-Day AQI Forecast",
                      height=380)
    return fig


def chart_pollutants(city_df: pd.DataFrame) -> go.Figure:
    """Stacked bar of latest pollutant readings."""
    latest = city_df.sort_values("Date").tail(30)
    cols   = [c for c in ["PM2.5","PM10","NO2","SO2","O3","CO"] if c in latest.columns]
    weekly = latest.set_index("Date")[cols].resample("W").mean().reset_index()

    fig = go.Figure()
    palette = ["#00d4aa","#0ea5e9","#eab308","#f97316","#a78bfa","#ec4899"]
    for i, col in enumerate(cols):
        fig.add_trace(go.Bar(
            x=weekly["Date"], y=weekly[col],
            name=col, marker_color=palette[i % len(palette)],
        ))
    fig.update_layout(**PLOTLY_LAYOUT, barmode="stack",
                      title="Weekly Pollutant Composition (last 30 days)",
                      height=300, legend=dict(orientation="h", y=-0.2))
    return fig


def chart_city_comparison(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart comparing mean AQI across all cities."""
    city_avg = (
        df.groupby("City")["AQI"].mean()
          .reset_index()
          .rename(columns={"AQI":"Mean_AQI"})
          .sort_values("Mean_AQI", ascending=True)
    )
    colors = [aqi_category(v)[1] for v in city_avg["Mean_AQI"]]
    fig = go.Figure(go.Bar(
        x=city_avg["Mean_AQI"], y=city_avg["City"],
        orientation="h", marker_color=colors,
        text=city_avg["Mean_AQI"].round(0).astype(int),
        textposition="outside",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title="Mean AQI by City (2015–2020)",
                      height=520, xaxis_title="Mean AQI")
    return fig


def chart_seasonal(df: pd.DataFrame) -> go.Figure:
    """Monthly average AQI across all cities."""
    df2 = df.copy()
    df2["Month"] = df2["Date"].dt.month
    monthly = df2.groupby("Month")["AQI"].mean().reset_index()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["Month_name"] = monthly["Month"].apply(lambda x: month_names[x-1])
    colors = [aqi_category(v)[1] for v in monthly["AQI"]]
    fig = go.Figure(go.Bar(
        x=monthly["Month_name"], y=monthly["AQI"],
        marker_color=colors,
        text=monthly["AQI"].round(0).astype(int),
        textposition="outside",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title="Seasonal AQI Pattern (all cities)",
                      height=280)
    return fig


# ==============================================================================
# SECTION 6 — PAGE RENDERERS
# ==============================================================================

# ─── Sidebar brand + navigation ────────────────────────────────────────────
def render_sidebar(username: str, role: str) -> str:
    with st.sidebar:
        st.markdown("""
        <div class="brand-bar">
            <span style="font-size:1.6rem">🌬️</span>
            <span class="brand-name">AirAware</span>
        </div>
        <hr style="margin:0 0 1rem 0">
        """, unsafe_allow_html=True)

        admin_badge = ""
        if role == "admin":
            admin_badge = '<span style="background:#7c3aed;color:#fff;padding:2px 8px;border-radius:999px;font-size:0.72rem">ADMIN</span>'

        st.markdown(
            f'<p style="color:#8b949e;font-size:0.82rem;margin-bottom:1rem">'
            f'Logged in as <strong style="color:#e6edf3">{username}</strong>'
            f'&nbsp;&nbsp;{admin_badge}'
            f'</p>',
            unsafe_allow_html=True,
        )

        pages = ["🏠  Overview", "📈  Forecast", "🔔  Alerts"]

        if role == "admin":
            pages.append("⚙️  Admin Panel")

        page = st.radio("Navigation", pages, label_visibility="collapsed")

        st.markdown("<hr>", unsafe_allow_html=True)

        if st.button("🚪  Logout", use_container_width=True):
            for key in ["authenticated", "username", "role"]:
                st.session_state.pop(key, None)
            st.rerun()

    return page


# ─── LOGIN / SIGNUP ────────────────────────────────────────────────────────
def render_auth():
    # Vertical spacer for centering
    st.markdown("<div style='height:5rem'></div>", unsafe_allow_html=True)

    # Center column for the auth card
    _, col_center, _ = st.columns([1, 1.2, 1])

    with col_center:
        st.markdown("""
        <div style="text-align:center;margin-bottom:2.5rem;padding:2rem;background:var(--bg-card);border:1px solid var(--border);border-radius:16px;box-shadow: 0 8px 24px rgba(0,0,0,0.2);">
            <div style="font-size:3.5rem; line-height:1; margin-bottom:0.8rem; filter: drop-shadow(0 4px 6px rgba(0,212,170,0.2));">🌬️</div>
            <div style="font-size:2.2rem;font-weight:700;
                 background:linear-gradient(135deg,#00d4aa,#0ea5e9);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                 margin-bottom:0.4rem;letter-spacing:-0.03em;">
                AirAware
            </div>
            <div style="color:#b0b8c1;font-size:0.95rem;font-weight:500;">
                Smart Air Quality Prediction System
            </div>
        </div>
        """, unsafe_allow_html=True)

        tab_login, tab_signup = st.tabs(["🔐  Sign In", "✨  Create Account"])

        # ── Login tab ──
        with tab_login:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            login_user = st.text_input("Username", placeholder="Enter your username", key="li_user")
            login_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="li_pass")

            st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
            if st.button("Sign In →", use_container_width=True, key="btn_login"):
                if not login_user or not login_pass:
                    st.error("Please fill in both fields.")
                else:
                    role = authenticate(login_user.strip(), login_pass)
                    if role:
                        st.session_state["authenticated"] = True
                        st.session_state["username"]      = login_user.strip()
                        st.session_state["role"]          = role
                        st.rerun()
                    else:
                        st.error("Invalid credentials. Please try again.")
            
            st.markdown(
                '<div style="text-align:center; margin-top:2rem; padding-top:1.5rem; border-top:1px dashed #30363d;">'
                '<p style="font-size:0.8rem;color:#8b949e;margin:0;">'
                'Quick Access Admin: <code style="color:#0ea5e9;background:rgba(14,165,233,0.1);padding:0.2rem 0.4rem;border-radius:4px;">admin</code> / <code style="color:#0ea5e9;background:rgba(14,165,233,0.1);padding:0.2rem 0.4rem;border-radius:4px;">admin123</code></p>'
                '</div>',
                unsafe_allow_html=True,
            )

        # ── Signup tab ──
        with tab_signup:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            su_user  = st.text_input("Choose Username", placeholder="e.g. smart_citizen", key="su_user")
            su_pass  = st.text_input("Choose Password", type="password",
                                      placeholder="Min. 6 characters", key="su_pass")
            su_pass2 = st.text_input("Confirm Password", type="password",
                                      placeholder="Repeat password", key="su_pass2")

            st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
            if st.button("Create Account ✨", use_container_width=True, key="btn_signup"):
                if su_pass != su_pass2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = signup(su_user.strip(), su_pass)
                    if ok:
                        st.success(msg)
                        st.info("Account created. Please switch to the **Sign In** tab.")
                    else:
                        st.error(msg)


# ─── PAGE 1 — OVERVIEW ──────────────────────────────────────────────────────
def render_overview(df: pd.DataFrame, model_bundle: Optional[dict]):
    st.markdown('<p class="section-header">🏠 Overview</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Real-time insights and historical analysis of India\'s air quality.</p>',
        unsafe_allow_html=True,
    )

    # ── City selector ──
    cities = sorted(df["City"].unique().tolist())
    city   = st.selectbox("Select City", cities,
                           index=cities.index("Delhi") if "Delhi" in cities else 0,
                           key="ov_city")

    city_df = df[df["City"] == city].sort_values("Date")

    # ── Top metrics ──
    latest   = city_df.dropna(subset=["AQI"]).iloc[-1]
    aqi_val  = latest["AQI"]
    cat, col = aqi_category(aqi_val)
    prev_row = city_df.dropna(subset=["AQI"]).iloc[-2] if len(city_df) >= 2 else None
    delta    = f"{aqi_val - prev_row['AQI']:+.1f} vs prev day" if prev_row is not None else None

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Current AQI", f"{aqi_val:.0f}", delta)
    m2.metric("Category", cat)
    m3.metric("Last Reading", str(latest["Date"].date()))
    m4.metric("PM2.5", f"{latest.get('PM2.5', 0):.1f} µg/m³"
              if pd.notna(latest.get("PM2.5")) else "N/A")
    m5.metric("PM10", f"{latest.get('PM10', 0):.1f} µg/m³"
              if pd.notna(latest.get("PM10")) else "N/A")

    # AQI badge
    st.markdown(
        f'<div style="margin:0.8rem 0 1.5rem">'
        f'Air quality is currently {colored_badge(cat, col)}</div>',
        unsafe_allow_html=True,
    )

    # ── Row 1: Historical trend + pollutant bar ──
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(chart_historical_aqi(city_df, city),
                        use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.plotly_chart(chart_pollutants(city_df),
                        use_container_width=True, config={"displayModeBar": False})

    # ── Row 2: City comparison + seasonal ──
    c3, c4 = st.columns([2, 3])
    with c3:
        st.plotly_chart(chart_seasonal(df),
                        use_container_width=True, config={"displayModeBar": False})
    with c4:
        st.plotly_chart(chart_city_comparison(df),
                        use_container_width=True, config={"displayModeBar": False})

    # ── Model details card ──
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p class="section-header" style="font-size:1.1rem">Model Details</p>',
                unsafe_allow_html=True)
    md1, md2, md3 = st.columns(3)
    with md1:
        st.markdown("""
        <div class="card" style="display: flex; flex-direction: column; gap: 0.5rem; justify-content: space-between;">
            <div style="color:#e6edf3;font-size:0.82rem;margin-bottom:0.1rem;font-weight:600;letter-spacing:0.05em">MODEL TYPE</div>
            <div style="font-size:1.1rem;font-weight:700;color:#ffffff">XGBoost Regressor</div>
            <div style="color:#b0b8c1;font-size:0.88rem;">
                Gradient boosted trees<br>800 estimators
            </div>
        </div>
        """, unsafe_allow_html=True)
    with md2:
        st.markdown("""
        <div class="card" style="display: flex; flex-direction: column; gap: 0.5rem; justify-content: space-between;">
            <div style="color:#e6edf3;font-size:0.82rem;margin-bottom:0.1rem;font-weight:600;letter-spacing:0.05em">FEATURES</div>
            <div style="font-size:0.88rem;line-height:1.7;color:#ffffff">
                AQI_lag1/2/3/7 · PM2.5/PM10 lags<br>
                7-day & 14-day rolling mean<br>
                Month/Day/Season · City encoding
            </div>
        </div>
        """, unsafe_allow_html=True)
    with md3:
        st.markdown("""
        <div class="card" style="display: flex; flex-direction: column; gap: 0.5rem; justify-content: space-between;">
            <div style="color:#e6edf3;font-size:0.82rem;margin-bottom:0.1rem;font-weight:600;letter-spacing:0.05em">VALIDATION</div>
            <div style="font-size:0.88rem;line-height:1.7;color:#ffffff">
                TimeSeriesSplit (5 folds)<br>
                No random splits — respects<br>
                temporal ordering
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Dataset stats ──
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p class="section-header" style="font-size:1.1rem">Dataset Insights</p>',
                unsafe_allow_html=True)
    ds1, ds2, ds3, ds4 = st.columns(4)
    ds1.metric("Total Records", f"{len(df):,}")
    ds2.metric("Cities", df["City"].nunique())
    ds3.metric("Date Range", f"{df['Date'].min().year} – {df['Date'].max().year}")
    ds4.metric("Pollutants Tracked", len(POLLUTANT_COLS))


# ─── PAGE 2 — FORECAST ──────────────────────────────────────────────────────
def render_forecast(df: pd.DataFrame, model_bundle: Optional[dict]):
    st.markdown('<p class="section-header">📈 Forecast</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Generate recursive AQI forecasts for any city.</p>',
        unsafe_allow_html=True,
    )

    if model_bundle is None:
        st.error(f"Model file `{MODEL_PATH}` not found. Please place it in the app directory.")
        return

    cities = sorted(df["City"].unique().tolist())

    # ── Controls ──
    col_a, col_b, col_c, col_d = st.columns([2, 1, 1, 1])
    with col_a:
        city = st.selectbox("Select City", cities,
                             index=cities.index("Delhi") if "Delhi" in cities else 0,
                             key="fc_city")
    with col_b:
        days = st.selectbox("Forecast Horizon", [7, 15, 30, 60],
                             index=2, key="fc_days",
                             format_func=lambda x: f"{x} days")
    with col_c:
        start_date = st.date_input("Start Date", date.today(), key="fc_start")
    with col_d:
        st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
        run = st.button("🔮  Generate Forecast", use_container_width=True)

    if run:
        with st.spinner(f"Forecasting {days} days for {city} from {start_date} …"):
            forecast_df = build_forecast(df, model_bundle, city, days, start_date)

        if forecast_df is None:
            st.error("Not enough historical data for this city to generate a forecast.")
            return

        st.session_state["forecast_df"]   = forecast_df
        st.session_state["forecast_city"] = city

    # ── Display results ──
    if "forecast_df" in st.session_state and st.session_state.get("forecast_city") == (
        city if run else st.session_state.get("forecast_city")
    ):
        forecast_df = st.session_state["forecast_df"]
        fc_city     = st.session_state["forecast_city"]

        # Summary metrics
        mean_aqi         = forecast_df["Predicted_AQI"].mean()
        max_row          = forecast_df.loc[forecast_df["Predicted_AQI"].idxmax()]
        min_row          = forecast_df.loc[forecast_df["Predicted_AQI"].idxmin()]
        above_200        = (forecast_df["Predicted_AQI"] > 200).sum()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean Forecast AQI", f"{mean_aqi:.0f}")
        s2.metric("Peak AQI",  f"{max_row['Predicted_AQI']:.0f}",
                  str(max_row["Date"].date()))
        s3.metric("Best Day",  f"{min_row['Predicted_AQI']:.0f}",
                  str(min_row["Date"].date()))
        s4.metric("Days > 200 (Poor+)", str(above_200),
                  "⚠️ Alert" if above_200 > 0 else "All clear")

        # Chart
        st.plotly_chart(chart_forecast(forecast_df, fc_city),
                        use_container_width=True, config={"displayModeBar": False})

        # Table
        st.markdown('<p style="font-weight:600;margin-bottom:0.5rem">Day-by-day Forecast</p>',
                    unsafe_allow_html=True)
        display_df = forecast_df[["Date","Predicted_AQI","Category"]].copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%a, %d %b %Y")
        display_df.columns = ["Date", "Predicted AQI", "Category"]

        # Color category column
        def style_cat(val):
            cat_colors_map = {
                "Good": "color:#22c55e",
                "Satisfactory": "color:#84cc16",
                "Moderate": "color:#eab308",
                "Poor": "color:#f97316",
                "Very Poor": "color:#ef4444",
                "Severe": "color:#c4b5fd",
            }
            return f"{cat_colors_map.get(val, '')}; font-weight: 600"

        st.dataframe(
            display_df.style.applymap(style_cat, subset=["Category"]),
            use_container_width=True, hide_index=True,
        )

        # Download
        csv_data = forecast_df[["Date","Predicted_AQI","Category"]].to_csv(index=False)
        st.download_button(
            "⬇️  Download Forecast CSV",
            data=csv_data,
            file_name=f"{fc_city.lower()}_forecast_{len(forecast_df)}day.csv",
            mime="text/csv",
        )


# ─── PAGE 3 — ALERTS ────────────────────────────────────────────────────────
def render_alerts(df: pd.DataFrame, model_bundle: Optional[dict]):
    st.markdown('<p class="section-header">🔔 Alerts</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Real-time AQI alerts and 7-day risk outlook.</p>',
        unsafe_allow_html=True,
    )

    cities = sorted(df["City"].unique().tolist())
    city   = st.selectbox("Select City", cities,
                           index=cities.index("Delhi") if "Delhi" in cities else 0,
                           key="al_city")

    city_df = df[df["City"] == city].sort_values("Date")
    latest  = city_df.dropna(subset=["AQI"]).iloc[-1]
    aqi_val = latest["AQI"]
    cat, color = aqi_category(aqi_val)
    alert_msg, alert_type = aqi_alert_message(aqi_val)

    # ── Big AQI display ──
    st.markdown(f"""
    <div class="card" style="text-align:center;padding:2rem">
        <div style="font-size:0.9rem;color:#8b949e;margin-bottom:0.5rem">
            CURRENT AQI — {city.upper()}
        </div>
        <div style="font-size:4rem;font-weight:700;color:{color};line-height:1">
            {aqi_val:.0f}
        </div>
        <div style="margin-top:0.8rem">
            {colored_badge(cat, color)}
        </div>
        <div style="color:#8b949e;font-size:0.82rem;margin-top:0.6rem">
            Last reading: {latest['Date'].strftime('%d %b %Y')}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Alert message ──
    getattr(st, alert_type)(alert_msg)

    # ── Health advisories ──
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p style="font-weight:600;margin-bottom:0.8rem">Health Advisories</p>',
                unsafe_allow_html=True)

    advisories = [
        ("👶 Children & Elderly", "Good" if aqi_val <= 100 else "Limit exposure" if aqi_val <= 200 else "Stay indoors"),
        ("🏃 Outdoor Exercise",   "Safe" if aqi_val <= 100 else "Reduce intensity" if aqi_val <= 200 else "Avoid outdoors"),
        ("😷 Mask Recommended",   "No" if aqi_val <= 150 else "Yes (N95)" if aqi_val <= 300 else "Yes (Required)"),
        ("🪟 Keep Windows Open",  "Yes" if aqi_val <= 100 else "Optional" if aqi_val <= 200 else "No — keep closed"),
        ("🌿 Air Purifier",       "Not needed" if aqi_val <= 100 else "Recommended" if aqi_val <= 200 else "Essential"),
    ]

    a1, a2 = st.columns(2)
    for i, (label, status) in enumerate(advisories):
        col = a1 if i % 2 == 0 else a2
        with col:
            is_warn = status.lower() in ("yes (required)", "stay indoors", "essential", "avoid outdoors")
            bg_col  = "#7f1d1d" if is_warn else "#1c2330"
            st.markdown(f"""
            <div class="card" style="background:{bg_col};padding:0.9rem 1.1rem">
                <div style="font-size:0.85rem;color:#8b949e">{label}</div>
                <div style="font-weight:600;font-size:0.98rem;margin-top:0.2rem">{status}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── 7-day forecast alerts ──
    if model_bundle is not None:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<p style="font-weight:600;margin-bottom:0.8rem">7-Day Forecast Outlook</p>',
                    unsafe_allow_html=True)
        with st.spinner("Loading 7-day outlook …"):
            fdf = build_forecast(df, model_bundle, city, 7)
        if fdf is not None:
            cols = st.columns(7)
            for i, (_, row) in enumerate(fdf.iterrows()):
                c, clr = aqi_category(row["Predicted_AQI"])
                text_col = "#0d1117" if clr in ("#22c55e","#84cc16","#eab308") else "#ffffff"
                with cols[i]:
                    st.markdown(f"""
                    <div style="background:{clr};border-radius:10px;padding:0.7rem 0.4rem;
                                text-align:center;color:{text_col}">
                        <div style="font-size:0.7rem;font-weight:600">
                            {row['Date'].strftime('%a')}</div>
                        <div style="font-size:0.65rem;margin-bottom:0.2rem">
                            {row['Date'].strftime('%d %b')}</div>
                        <div style="font-size:1.15rem;font-weight:700">
                            {row['Predicted_AQI']:.0f}</div>
                        <div style="font-size:0.6rem;margin-top:0.2rem">{c}</div>
                    </div>
                    """, unsafe_allow_html=True)

    # ── Historical alert days ──
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p style="font-weight:600;margin-bottom:0.8rem">Recent High-Risk Days</p>',
                unsafe_allow_html=True)
    bad_days = (
        city_df[city_df["AQI"] > 200]
        .sort_values("Date", ascending=False)
        .head(10)[["Date","AQI"]]
        .copy()
    )
    if bad_days.empty:
        st.success(f"No days with AQI > 200 in the dataset for {city}.")
    else:
        bad_days["Category"] = bad_days["AQI"].apply(lambda v: aqi_category(v)[0])
        bad_days["Date"]     = bad_days["Date"].dt.strftime("%d %b %Y")
        bad_days["AQI"]      = bad_days["AQI"].round(0).astype(int)
        st.dataframe(bad_days, use_container_width=True, hide_index=True)


# ─── PAGE 4 — ADMIN PANEL ────────────────────────────────────────────────────
def render_admin(df: pd.DataFrame):
    st.markdown('<p class="section-header">⚙️ Admin Panel</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Upload datasets and manage model retraining.</p>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["  Upload Dataset  ", "  Retrain Model  ", "  User Management  "])

    # ── Upload ──
    with tab1:
        st.markdown('<p style="font-weight:600;margin-bottom:0.8rem">Upload New Dataset</p>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload a CSV file (same format as city_day.csv)",
            type=["csv"], key="admin_upload",
        )
        if uploaded is not None:
            try:
                new_df = pd.read_csv(uploaded)
                st.success(f"File uploaded successfully — {len(new_df):,} rows, "
                           f"{new_df['City'].nunique()} cities detected.")
                st.dataframe(new_df.head(10), use_container_width=True)

                if st.button("💾  Save as new dataset", key="btn_save_ds"):
                    new_df.to_csv(DATA_PATH, index=False)
                    st.success(f"Dataset saved to `{DATA_PATH}`. "
                               "Refresh the app to use the new data.")
                    load_dataset.clear()
            except Exception as e:
                st.error(f"Error reading file: {e}")

    # ── Retrain ──
    with tab2:
        st.markdown('<p style="font-weight:600;margin-bottom:0.5rem">Model Retraining</p>',
                    unsafe_allow_html=True)
        st.info(
            "This will retrain the XGBoost model on the current dataset "
            "using the same pipeline (TimeSeriesSplit + feature engineering). "
            "Depending on dataset size, this may take 1–3 minutes."
        )

        city_count = df["City"].nunique()
        row_count  = len(df)
        st.markdown(f"""
        <div class="card">
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem">
                <div>
                    <div style="color:#8b949e;font-size:0.78rem">DATASET ROWS</div>
                    <div style="font-size:1.2rem;font-weight:600">{row_count:,}</div>
                </div>
                <div>
                    <div style="color:#8b949e;font-size:0.78rem">CITIES</div>
                    <div style="font-size:1.2rem;font-weight:600">{city_count}</div>
                </div>
                <div>
                    <div style="color:#8b949e;font-size:0.78rem">MODEL FILE</div>
                    <div style="font-size:1.2rem;font-weight:600">
                        {"✅ Found" if os.path.exists(MODEL_PATH) else "❌ Missing"}
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔁  Start Retraining", key="btn_retrain", type="primary"):
            progress = st.progress(0, text="Initialising …")
            try:
                import time
                # ── Real lightweight retrain using the pipeline logic ──
                from sklearn.preprocessing   import LabelEncoder
                from sklearn.model_selection import TimeSeriesSplit
                from sklearn.metrics         import mean_absolute_error

                progress.progress(10, "Preprocessing data …")
                df_rt = df.copy()
                pollutants = POLLUTANT_COLS
                df_rt[pollutants + ["AQI"]] = (
                    df_rt.groupby("City")[pollutants + ["AQI"]]
                         .transform(lambda s: s.ffill().bfill().interpolate())
                )
                df_rt = df_rt.dropna(subset=["AQI"])

                progress.progress(25, "Engineering features …")
                le = LabelEncoder()
                df_rt["City_enc"] = le.fit_transform(df_rt["City"])
                df_rt["Month"]    = pd.to_datetime(df_rt["Date"]).dt.month
                df_rt["DayOfWeek"]= pd.to_datetime(df_rt["Date"]).dt.dayofweek
                df_rt["Year"]     = pd.to_datetime(df_rt["Date"]).dt.year

                for col, lags in [("AQI",[1,2,3,7]),("PM2.5",[1,2,3]),("PM10",[1,2])]:
                    safe = col.replace(".","")
                    for lag in lags:
                        df_rt[f"{safe}_lag{lag}"] = df_rt.groupby("City")[col].shift(lag)

                for col, w in [("AQI",7),("AQI",14),("PM2.5",7),("PM10",7)]:
                    safe = col.replace(".","")
                    df_rt[f"{safe}_roll{w}_mean"] = (
                        df_rt.groupby("City")[col]
                             .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
                    )
                    df_rt[f"{safe}_roll{w}_std"] = (
                        df_rt.groupby("City")[col]
                             .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).std())
                    )

                lag_roll = [c for c in df_rt.columns if "_lag" in c or "_roll" in c]
                df_rt    = df_rt.dropna(subset=lag_roll)

                base = [c for c in pollutants if c in df_rt.columns]
                time_f = ["Year","Month","DayOfWeek","City_enc"]
                feat_cols = base + time_f + lag_roll

                progress.progress(45, "Training XGBoost …")
                try:
                    import xgboost as xgb
                    model_rt = xgb.XGBRegressor(
                        n_estimators=400, learning_rate=0.08,
                        max_depth=5, subsample=0.8,
                        random_state=42, verbosity=0, n_jobs=-1,
                    )
                except ImportError:
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    model_rt = HistGradientBoostingRegressor(
                        max_iter=400, learning_rate=0.08,
                        max_depth=5, random_state=42,
                    )

                df_sorted = df_rt.sort_values("Date").reset_index(drop=True)
                X = df_sorted[feat_cols].values
                y = df_sorted["AQI"].values

                tscv = TimeSeriesSplit(n_splits=3)
                maes = []
                for tr_idx, te_idx in tscv.split(X):
                    model_rt.fit(X[tr_idx], y[tr_idx])
                    preds = np.clip(model_rt.predict(X[te_idx]), 0, None)
                    maes.append(mean_absolute_error(y[te_idx], preds))

                progress.progress(85, "Saving model …")
                bundle = {
                    "model": model_rt,
                    "feature_cols": feat_cols,
                    "label_encoder": le,
                    "metrics": {"mae": float(np.mean(maes))},
                    "cv_scores": list(enumerate(maes)),
                }
                with open(MODEL_PATH, "wb") as f:
                    pickle.dump(bundle, f)

                progress.progress(100, "Done!")
                time.sleep(0.5)
                progress.empty()
                st.success(
                    f"✅ Model retrained successfully! "
                    f"Mean CV MAE: {np.mean(maes):.2f} AQI units. "
                    f"Saved to `{MODEL_PATH}`."
                )
                load_model.clear()

            except Exception as e:
                progress.empty()
                st.error(f"Retraining failed: {e}")
                st.exception(e)

    # ── User management ──
    with tab3:
        st.markdown('<p style="font-weight:600;margin-bottom:0.5rem">Registered Users</p>',
                    unsafe_allow_html=True)
        users = _load_users()
        if not users:
            st.info("No registered users yet.")
        else:
            user_df = pd.DataFrame(
                [{"Username": u, "Role": "Admin" if u == ADMIN_USER else "User"}
                 for u in users.keys()]
            )
            st.dataframe(user_df, use_container_width=True, hide_index=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<p style="font-weight:600;margin-bottom:0.5rem">Delete User</p>',
                    unsafe_allow_html=True)
        if users:
            del_user = st.selectbox("Select user to delete",
                                     list(users.keys()), key="del_user")
            if st.button("🗑️  Delete User", key="btn_del_user"):
                users.pop(del_user, None)
                _save_users(users)
                st.success(f"User `{del_user}` deleted.")
                st.rerun()
        else:
            st.write("No users to delete.")


# ==============================================================================
# SECTION 7 — MAIN CONTROLLER
# ==============================================================================

def main():
    # ── Session state defaults ──
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    # ── Auth gate ──
    if not st.session_state["authenticated"]:
        render_auth()
        return

    # ── Load data & model ──
    username = st.session_state.get("username", "User")
    role     = st.session_state.get("role", "user")

    with st.spinner("Loading data …"):
        try:
            df = load_dataset(DATA_PATH)
        except FileNotFoundError:
            st.error(
                f"Dataset `{DATA_PATH}` not found. "
                "Please place `city_day.csv` in the same directory as `app.py`."
            )
            if st.button("Logout"):
                st.session_state.clear()
                st.rerun()
            return

    model_bundle = load_model(MODEL_PATH)
    if model_bundle is None:
        st.sidebar.warning(f"⚠️ `{MODEL_PATH}` not found. Forecast disabled.")

    # ── Render sidebar + get active page ──
    page = render_sidebar(username, role)

    # ── Route to page ──
    if "Overview" in page:
        render_overview(df, model_bundle)
    elif "Forecast" in page:
        render_forecast(df, model_bundle)
    elif "Alerts" in page:
        render_alerts(df, model_bundle)
    elif "Admin" in page:
        if role == "admin":
            render_admin(df)
        else:
            st.error("Access denied. Admin privileges required.")


if __name__ == "__main__":
    main()
