# ============================================================
# app.py — StockSense AI  |  streamlit run app.py
# ============================================================

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta

st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, .stApp {
    background: #0c0f1a !important;
    color: #e8eaf0 !important;
    font-family: 'Syne', sans-serif !important;
}
.main .block-container { padding: 2rem 2.5rem !important; max-width: 1280px; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #10141f !important;
    border-right: 1px solid #1e2535 !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1.25rem; }

[data-testid="stSidebar"] label {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
[data-testid="stSidebar"] .stTextInput input {
    background: #161c2d !important;
    border: 1.5px solid #1e2d4a !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
    padding: 10px 14px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] .stTextInput input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}

/* ── SLIDER ── */
[data-testid="stSlider"] .stSlider > div > div > div {
    background: #6366f1 !important;
}

/* ── BUTTON ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 1.5rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    width: 100% !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 4px 16px rgba(99,102,241,0.35) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 24px rgba(99,102,241,0.5) !important;
    transform: translateY(-1px) !important;
}

/* ── DATAFRAME ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1e2535 !important;
    border-radius: 14px !important;
    overflow: hidden;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ── HERO BANNER ── */
.hero {
    background: #10141f;
    border: 1px solid #1e2535;
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}
.hero-left { position: relative; z-index: 1; }
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #e8eaf0;
    letter-spacing: -1px;
    line-height: 1.1;
    margin: 0;
}
.hero-title span { color: #6366f1; }
.hero-sub { color: #4a5568; font-size: 0.88rem; margin-top: 0.4rem; font-weight: 400; }
.hero-badge {
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.3);
    color: #818cf8;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-top: 1rem;
    display: inline-block;
    letter-spacing: 0.5px;
}
.hero-ticker {
    font-family: 'DM Mono', monospace;
    font-size: 3rem;
    font-weight: 500;
    color: #1e2535;
    letter-spacing: -2px;
    user-select: none;
    position: relative; z-index: 1;
}

/* ── SECTION TITLE ── */
.sec-title {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #4a5568;
    margin: 1.75rem 0 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sec-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e2535;
}

/* ── METRIC CARDS ── */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}
.mcard {
    background: #10141f;
    border: 1px solid #1e2535;
    border-radius: 16px;
    padding: 1.1rem 1.25rem;
    position: relative;
    overflow: hidden;
}
.mcard-accent {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}
.mcard-label {
    font-size: 0.7rem;
    color: #4a5568;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    font-weight: 600;
    margin-bottom: 8px;
}
.mcard-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #e8eaf0;
    font-family: 'DM Mono', monospace;
    letter-spacing: -0.5px;
    line-height: 1.1;
}
.mcard-value.up   { color: #34d399; }
.mcard-value.down { color: #f87171; }
.mcard-sub {
    font-size: 0.72rem;
    color: #4a5568;
    margin-top: 5px;
}

/* ── CHART WRAPPER ── */
.chart-card {
    background: #10141f;
    border: 1px solid #1e2535;
    border-radius: 18px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.5rem;
}

/* ── SIDEBAR WIDGETS ── */
.profile-block {
    background: #161c2d;
    border: 1px solid #1e2535;
    border-radius: 14px;
    padding: 1rem 1.1rem;
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 1.5rem;
}
.p-avatar {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 1rem; color: #fff; flex-shrink: 0;
}
.p-name  { font-weight: 700; font-size: 0.9rem; color: #e8eaf0; }
.p-role  { font-size: 0.72rem; color: #4a5568; margin-top: 2px; }

.sb-section {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #334155;
    margin: 1.25rem 0 0.5rem 0;
}
.chips { display: flex; flex-wrap: wrap; gap: 5px; }
.chip {
    background: #161c2d;
    border: 1px solid #1e2535;
    color: #818cf8;
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 0.7rem;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
    cursor: default;
}
.steps { display: flex; flex-direction: column; gap: 5px; }
.step {
    display: flex; align-items: flex-start; gap: 9px;
    background: #161c2d;
    border: 1px solid #1e2535;
    border-radius: 9px;
    padding: 7px 9px;
}
.snum {
    min-width: 18px; height: 18px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: #fff; border-radius: 5px;
    font-size: 0.65rem; font-weight: 800;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.stxt { font-size: 0.75rem; color: #64748b; line-height: 1.4; }

/* ── DISCLAIMER ── */
.disclaimer {
    background: #161c2d;
    border: 1px solid #2d3748;
    border-left: 3px solid #f59e0b;
    border-radius: 0 10px 10px 0;
    padding: 0.7rem 1rem;
    font-size: 0.78rem;
    color: #92400e;
    color: #b45309;
    margin-top: 1.5rem;
}

/* ── FOOTER ── */
.footer {
    margin-top: 2.5rem;
    padding: 1.25rem 0;
    border-top: 1px solid #1e2535;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #334155;
}
.footer a { color: #6366f1; text-decoration: none; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        with open("best_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        return None, None


@st.cache_data(ttl=3600)
def fetch_data(ticker, period="2y"):
    df = yf.download(ticker, period=period, auto_adjust=True)
    return df[['Close', 'High', 'Low', 'Volume']].dropna()


def predict_future(model, scaler, last_60, n_days=30):
    predictions, seq = [], last_60.copy()
    for _ in range(n_days):
        pred = model.predict(seq[-60:].reshape(1, -1))[0]
        predictions.append(pred)
        seq = np.append(seq, pred)
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()


# ── SIDEBAR ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="profile-block">
        <div class="p-avatar">S</div>
        <div><div class="p-name">Sameer Sahu</div><div class="p-role">AI / ML Engineer</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Configuration</div>', unsafe_allow_html=True)
    ticker = st.text_input("Stock Ticker Symbol", value="TCS.NS",
                           help="Use .NS suffix for NSE stocks — e.g. RELIANCE.NS, INFY.NS")
    forecast_days = st.slider("Forecast Horizon (days)", 7, 60, 30)
    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("Run Prediction →")

    st.markdown('<div class="sb-section">Popular NSE Stocks</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="chips">
        <span class="chip">TCS.NS</span><span class="chip">INFY.NS</span>
        <span class="chip">RELIANCE.NS</span><span class="chip">HDFCBANK.NS</span>
        <span class="chip">WIPRO.NS</span><span class="chip">BAJFINANCE.NS</span>
        <span class="chip">ADANIENT.NS</span><span class="chip">TATAMOTORS.NS</span>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sb-section">How It Works</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="steps">
        <div class="step"><div class="snum">1</div><div class="stxt">Fetch 2 years of live NSE / BSE data</div></div>
        <div class="step"><div class="snum">2</div><div class="stxt">Normalize prices via MinMaxScaler</div></div>
        <div class="step"><div class="snum">3</div><div class="stxt">ML model runs on 60-day windows</div></div>
        <div class="step"><div class="snum">4</div><div class="stxt">Forecast next N days with ±3% band</div></div>
    </div>""", unsafe_allow_html=True)


# ── HERO ────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <div class="hero-left">
        <p class="hero-title">Stock<span>Sense</span> AI</p>
        <p class="hero-sub">Indian stock price forecasting · Real-time NSE / BSE data</p>
        <span class="hero-badge">Gradient Boosting · Built by Sameer Sahu</span>
    </div>
    <div class="hero-ticker">NSE<br>BSE</div>
</div>
""", unsafe_allow_html=True)

# ── LOAD MODEL ──────────────────────────────────────────────
model, scaler = load_model()
if model is None:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

# ── FETCH DATA ──────────────────────────────────────────────
with st.spinner(f"Fetching live data for {ticker}..."):
    try:
        df = fetch_data(ticker)
    except Exception:
        st.error(f"Could not fetch data for **{ticker}**. Please check the ticker symbol.")
        st.stop()

# ── METRICS ─────────────────────────────────────────────────
current_price = float(np.array(df['Close'].values[-1]).flatten()[0])
prev_price    = float(np.array(df['Close'].values[-2]).flatten()[0])
change        = current_price - prev_price
change_pct    = (change / prev_price) * 100
high_52w      = float(np.array(df['Close'].values[-252:]).flatten().max())
low_52w       = float(np.array(df['Close'].values[-252:]).flatten().min())
avg_vol       = int(df['Volume'].values[-20:].mean())

up_down = "up" if change >= 0 else "down"
arrow   = "▲"  if change >= 0 else "▼"
sign    = "+"  if change >= 0 else ""

# accent colour per card: indigo / green or red / purple / amber
c1 = "linear-gradient(90deg,#6366f1,#8b5cf6)"
c2 = "linear-gradient(90deg,#34d399,#10b981)" if change >= 0 else "linear-gradient(90deg,#f87171,#ef4444)"
c3 = "linear-gradient(90deg,#a78bfa,#7c3aed)"
c4 = "linear-gradient(90deg,#fbbf24,#f59e0b)"

st.markdown('<div class="sec-title">Market Snapshot</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="metrics-grid">
    <div class="mcard">
        <div class="mcard-accent" style="background:{c1}"></div>
        <div class="mcard-label">Current Price</div>
        <div class="mcard-value">₹{current_price:,.2f}</div>
        <div class="mcard-sub">{ticker}</div>
    </div>
    <div class="mcard">
        <div class="mcard-accent" style="background:{c2}"></div>
        <div class="mcard-label">Today's Change</div>
        <div class="mcard-value {up_down}">{arrow} {abs(change_pct):.2f}%</div>
        <div class="mcard-sub">{sign}₹{change:.2f} today</div>
    </div>
    <div class="mcard">
        <div class="mcard-accent" style="background:{c3}"></div>
        <div class="mcard-label">52-Week Range</div>
        <div class="mcard-value" style="font-size:1.1rem;padding-top:4px;">₹{low_52w:,.0f} – ₹{high_52w:,.0f}</div>
        <div class="mcard-sub">Low / High</div>
    </div>
    <div class="mcard">
        <div class="mcard-accent" style="background:{c4}"></div>
        <div class="mcard-label">Avg Volume (20d)</div>
        <div class="mcard-value" style="font-size:1.15rem;padding-top:4px;">{avg_vol:,}</div>
        <div class="mcard-sub">shares / day</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── PREDICT ─────────────────────────────────────────────────
SEQ_LEN = 60
close   = df['Close'].values.reshape(-1, 1)
scaled  = scaler.transform(close)

X_all           = np.array([scaled[i-SEQ_LEN:i, 0] for i in range(SEQ_LEN, len(scaled))])
hist_preds_real = scaler.inverse_transform(model.predict(X_all).reshape(-1, 1))
hist_dates      = df.index[SEQ_LEN:]

future_prices = predict_future(model, scaler, scaled[-60:].flatten(), n_days=forecast_days)
future_dates  = pd.date_range(start=df.index[-1] + timedelta(days=1),
                               periods=forecast_days, freq='B')

# ── CHART ───────────────────────────────────────────────────
st.markdown('<div class="sec-title">Price Chart & AI Forecast</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-card">', unsafe_allow_html=True)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    vertical_spacing=0.04, row_heights=[0.78, 0.22])

fig.add_trace(go.Scatter(
    x=df.index[-200:], y=df['Close'].values[-200:],
    name="Actual Price", line=dict(color="#c7d2fe", width=1.8)
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=hist_dates[-200:], y=hist_preds_real[-200:].flatten(),
    name="Model Fit", line=dict(color="#818cf8", width=1.4, dash="dot"), opacity=0.75
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=future_dates, y=future_prices,
    name=f"{forecast_days}-Day Forecast",
    line=dict(color="#34d399", width=2.4),
    mode="lines+markers",
    marker=dict(size=5, color="#34d399", line=dict(color="#10141f", width=1.2))
), row=1, col=1)

upper = future_prices * 1.03
lower = future_prices * 0.97
fig.add_trace(go.Scatter(
    x=list(future_dates) + list(future_dates[::-1]),
    y=list(upper) + list(lower[::-1]),
    fill='toself', fillcolor='rgba(52,211,153,0.07)',
    line=dict(color='rgba(0,0,0,0)'),
    name="±3% Band", hoverinfo="skip"
), row=1, col=1)

bar_colors = [
    '#34d399' if df['Close'].values[i] >= df['Close'].values[i-1] else '#f87171'
    for i in range(1, len(df))
]
fig.add_trace(go.Bar(
    x=df.index[-200:], y=df['Volume'].values[-200:],
    name="Volume", marker_color=bar_colors[-200:],
    marker_line_width=0, opacity=0.6
), row=2, col=1)

bg = "#10141f"
grid = "#161c2d"
fig.update_layout(
    paper_bgcolor=bg, plot_bgcolor=bg,
    font=dict(color="#4a5568", family="Syne", size=11),
    xaxis=dict(
        gridcolor=grid, showgrid=True, linecolor="#1e2535",
        rangeselector=dict(
            buttons=[
                dict(count=1,  label="1M",  step="month", stepmode="backward"),
                dict(count=3,  label="3M",  step="month", stepmode="backward"),
                dict(count=6,  label="6M",  step="month", stepmode="backward"),
                dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="#161c2d", activecolor="#6366f1",
            bordercolor="#1e2535", borderwidth=1,
            font=dict(color="#c7d2fe", size=11),
            x=0, xanchor="left",
        )
    ),
    xaxis2=dict(gridcolor=grid, linecolor="#1e2535", title_text="Date", title_font_size=11),
    yaxis=dict(gridcolor=grid, showgrid=True, linecolor="#1e2535",
               title_text="Price (₹)", title_font_size=11, tickprefix="₹"),
    yaxis2=dict(gridcolor=grid, showgrid=False, linecolor="#1e2535",
                title_text="Volume", title_font_size=11),
    legend=dict(
        bgcolor="rgba(16,20,31,0.95)", bordercolor="#1e2535", borderwidth=1,
        orientation="h",
        yanchor="top", y=-0.18,   # below the x-axis (months/year)
        xanchor="left", x=0,       # aligned to left
        font=dict(size=11, color="#94a3b8")
    ),
    height=580, hovermode="x unified",
    margin=dict(l=0, r=0, t=50, b=60),  # extra bottom margin for legend
    modebar=dict(
        orientation="v",           # vertical stack on the right
        bgcolor="rgba(16,20,31,0.9)",
        color="#6366f1",
        activecolor="#34d399",
        remove=["lasso2d", "select2d", "autoScale2d", "toggleSpikelines",
                "hoverCompareCartesian", "hoverClosestCartesian"],
        add=[]
    )
)
st.plotly_chart(
    fig,
    use_container_width=True,
    config=dict(
        displayModeBar=True,
        displaylogo=False,
        modeBarButtonsToAdd=["zoom2d", "zoomIn2d", "zoomOut2d",
                             "pan2d", "resetScale2d", "toImage"],
        modeBarButtonsToRemove=["lasso2d", "select2d", "autoScale2d",
                                "toggleSpikelines", "hoverCompareCartesian",
                                "hoverClosestCartesian"],
        toImageButtonOptions=dict(
            format="png",
            filename=f"StockSense_{ticker}_forecast",
            height=580,
            width=1400,
            scale=2
        )
    )
)
st.markdown('</div>', unsafe_allow_html=True)

# ── FORECAST TABLE ───────────────────────────────────────────
st.markdown(f'<div class="sec-title">{forecast_days}-Day Price Forecast</div>',
            unsafe_allow_html=True)

forecast_df = pd.DataFrame({
    "Date":              future_dates.strftime("%d %b %Y"),
    "Predicted Price":   [f"₹{p:,.2f}" for p in future_prices],
    "Change vs Today":   [f"{((p-current_price)/current_price*100):+.2f}%" for p in future_prices],
    "Upper Band (+3%)":  [f"₹{p*1.03:,.2f}" for p in future_prices],
    "Lower Band (−3%)":  [f"₹{p*0.97:,.2f}" for p in future_prices],
})
st.dataframe(forecast_df, use_container_width=True, hide_index=True)

st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Educational project only</strong> — not financial advice.
    Stock markets are inherently unpredictable. Do not base investment decisions on this tool.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <span>Built by <strong style="color:#818cf8">Sameer Sahu</strong> · AI / ML Engineer</span>
    <span>
        <a href="YOUR_GITHUB_URL" target="_blank">GitHub</a> &nbsp;·&nbsp;
        <a href="YOUR_LINKEDIN_URL" target="_blank">LinkedIn</a>
    </span>
</div>
""", unsafe_allow_html=True)
