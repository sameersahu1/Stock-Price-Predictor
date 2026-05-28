# ============================================================
# app.py — Redesigned Version
# Command: streamlit run app.py
# ============================================================

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── FULL CUSTOM CSS ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, .stApp {
    background-color: #0a0e1a !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}
.main .block-container { padding: 2rem 2.5rem 2rem 2.5rem; }

.hero {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0a0e1a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(ellipse at center, rgba(0,212,170,0.05) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00ffcc, #0099ff, #00ffcc);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shine 3s linear infinite;
    margin: 0; line-height: 1.1;
}
@keyframes shine { to { background-position: 200% center; } }
.hero-sub { color: #64748b; font-size: 1rem; margin-top: 0.5rem; font-weight: 400; letter-spacing: 0.5px; }
.hero-badge {
    display: inline-block;
    background: rgba(0,212,170,0.1);
    border: 1px solid rgba(0,212,170,0.3);
    color: #00d4aa;
    padding: 4px 14px; border-radius: 20px;
    font-size: 12px; font-weight: 500; margin-top: 1rem; letter-spacing: 0.5px;
}

.metric-card {
    background: linear-gradient(135deg, #0d1b2a, #111827);
    border-radius: 16px; padding: 1.5rem;
    text-align: center; border: 1px solid #1e3a5f;
    transition: all 0.3s ease; position: relative; overflow: hidden;
}
.metric-card::after {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #00ffcc, #0099ff);
    opacity: 0; transition: opacity 0.3s ease;
}
.metric-card:hover { border-color: #00d4aa; transform: translateY(-2px); box-shadow: 0 8px 30px rgba(0,212,170,0.15); }
.metric-card:hover::after { opacity: 1; }
.metric-value { font-size: 1.7rem; font-weight: 700; color: #00ffcc; line-height: 1.2; }
.metric-value.red { color: #ff4757; }
.metric-value.green { color: #00ffcc; }
.metric-label { font-size: 0.75rem; color: #475569; margin-top: 6px; text-transform: uppercase; letter-spacing: 1px; font-weight: 500; }
.metric-icon { font-size: 1.5rem; margin-bottom: 8px; }

.section-header {
    font-size: 1.1rem; font-weight: 600; color: #e2e8f0;
    margin: 2rem 0 1rem 0; display: flex; align-items: center; gap: 10px;
}
.section-header::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, #1e3a5f, transparent);
}

[data-testid="stSidebar"] {
    background: #0d1520 !important;
    border-right: 1px solid #1e3a5f !important;
}
[data-testid="stSidebar"] .stTextInput input {
    background: #111827 !important; border: 1px solid #1e3a5f !important;
    border-radius: 10px !important; color: #e2e8f0 !important;
    padding: 10px 14px !important; font-size: 1rem !important;
}
[data-testid="stSidebar"] .stTextInput input:focus {
    border-color: #00d4aa !important;
    box-shadow: 0 0 0 3px rgba(0,212,170,0.1) !important;
}

.sidebar-profile {
    background: linear-gradient(135deg, #0d1b2a, #111827);
    border: 1px solid #1e3a5f; border-radius: 14px;
    padding: 1.2rem; text-align: center; margin-bottom: 1.5rem;
}
.sidebar-name { font-weight: 600; font-size: 1rem; color: #e2e8f0; }
.sidebar-role { font-size: 0.75rem; color: #64748b; margin-top: 3px; }
.sidebar-avatar {
    width: 52px; height: 52px;
    background: linear-gradient(135deg, #00ffcc, #0099ff);
    border-radius: 50%; margin: 0 auto 10px auto;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; font-weight: 700; color: #0a0e1a;
}

.stButton > button {
    background: linear-gradient(135deg, #00d4aa, #0099ff) !important;
    color: #0a0e1a !important; border: none !important;
    border-radius: 12px !important; padding: 0.7rem 1.5rem !important;
    font-weight: 700 !important; font-size: 0.95rem !important;
    width: 100% !important; letter-spacing: 0.5px !important;
    box-shadow: 0 4px 20px rgba(0,212,170,0.3) !important;
}
.stButton > button:hover { transform: translateY(-1px) !important; box-shadow: 0 8px 30px rgba(0,212,170,0.4) !important; }

.ticker-chip {
    display: inline-block;
    background: rgba(0,212,170,0.08); border: 1px solid rgba(0,212,170,0.2);
    color: #00d4aa; padding: 3px 10px; border-radius: 20px;
    font-size: 11px; margin: 2px; font-weight: 500;
}

.step-card {
    background: #0d1b2a; border: 1px solid #1e3a5f;
    border-radius: 10px; padding: 0.8rem 1rem; margin-bottom: 8px;
    display: flex; align-items: center; gap: 12px;
    font-size: 0.8rem; color: #94a3b8;
}
.step-num {
    background: linear-gradient(135deg, #00d4aa, #0099ff);
    color: #0a0e1a; width: 24px; height: 24px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.75rem; flex-shrink: 0;
}

.footer {
    margin-top: 3rem; padding: 1.5rem;
    border-top: 1px solid #1e3a5f;
    text-align: center; color: #475569; font-size: 0.8rem;
}
.footer a { color: #00d4aa; text-decoration: none; }

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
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
    predictions = []
    seq = last_60.copy()
    for _ in range(n_days):
        x = seq[-60:].reshape(1, -1)
        pred = model.predict(x)[0]
        predictions.append(pred)
        seq = np.append(seq, pred)
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()


# ── SIDEBAR ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-profile">
        <div class="sidebar-avatar">S</div>
        <div class="sidebar-name">Sameer Sahu</div>
        <div class="sidebar-role">AI / ML Engineer</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Settings")
    ticker = st.text_input("Stock Ticker Symbol", value="TCS.NS",
        help="Add .NS for NSE stocks. Example: RELIANCE.NS, INFY.NS")
    forecast_days = st.slider("📅 Forecast Days", 7, 60, 30)
    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🚀 Run Prediction")

    st.markdown("### 🇮🇳 Popular Stocks")
    st.markdown("""
    <div>
        <span class="ticker-chip">TCS.NS</span>
        <span class="ticker-chip">INFY.NS</span>
        <span class="ticker-chip">RELIANCE.NS</span>
        <span class="ticker-chip">HDFCBANK.NS</span>
        <span class="ticker-chip">WIPRO.NS</span>
        <span class="ticker-chip">BAJFINANCE.NS</span>
        <span class="ticker-chip">ADANIENT.NS</span>
        <span class="ticker-chip">TATAMOTORS.NS</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🧠 How It Works")
    st.markdown("""
    <div class="step-card"><div class="step-num">1</div>Fetch 2 years of live stock data</div>
    <div class="step-card"><div class="step-num">2</div>Normalize prices using MinMaxScaler</div>
    <div class="step-card"><div class="step-num">3</div>ML model predicts on 60-day sequences</div>
    <div class="step-card"><div class="step-num">4</div>Forecast next N days with confidence band</div>
    """, unsafe_allow_html=True)


# ── HERO ────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <p class="hero-title">StockSense AI 📈</p>
    <p class="hero-sub">Predict Indian stock prices using Machine Learning · Real-time NSE/BSE data</p>
    <span class="hero-badge">⚡ Powered by Gradient Boosting · Built by Sameer Sahu</span>
</div>
""", unsafe_allow_html=True)

# ── LOAD MODEL ──────────────────────────────────────────────
model, scaler = load_model()
if model is None:
    st.error("⚠️ Model not found! Run `python train_model.py` first.")
    st.stop()

# ── FETCH DATA ──────────────────────────────────────────────
with st.spinner(f"⏳ Fetching live data for **{ticker}**..."):
    try:
        df = fetch_data(ticker)
    except Exception:
        st.error(f"❌ Could not fetch data for **{ticker}**. Check the ticker symbol.")
        st.stop()

# ── METRICS ─────────────────────────────────────────────────
current_price = float(df['Close'].values[-1])
prev_price    = float(df['Close'].values[-2])
change        = current_price - prev_price
change_pct    = (change / prev_price) * 100
high_52w      = float(df['Close'].values[-252:].max())
low_52w       = float(df['Close'].values[-252:].min())

st.markdown('<div class="section-header">📊 Live Market Snapshot</div>', unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-icon">💰</div>
        <div class="metric-value">₹{current_price:,.2f}</div>
        <div class="metric-label">Current Price</div></div>""", unsafe_allow_html=True)
with col2:
    c = "green" if change >= 0 else "red"
    arrow = "▲" if change >= 0 else "▼"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-icon">{"📈" if change >= 0 else "📉"}</div>
        <div class="metric-value {c}">{arrow} {change_pct:.2f}%</div>
        <div class="metric-label">Today's Change</div></div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-icon">🏔️</div>
        <div class="metric-value">₹{high_52w:,.2f}</div>
        <div class="metric-label">52-Week High</div></div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-icon">🏝️</div>
        <div class="metric-value">₹{low_52w:,.2f}</div>
        <div class="metric-label">52-Week Low</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── PREDICT ─────────────────────────────────────────────────
SEQ_LEN = 60
close   = df['Close'].values.reshape(-1, 1)
scaled  = scaler.transform(close)

X_all = [scaled[i-SEQ_LEN:i, 0] for i in range(SEQ_LEN, len(scaled))]
X_all = np.array(X_all)

hist_preds      = model.predict(X_all).reshape(-1, 1)
hist_preds_real = scaler.inverse_transform(hist_preds)
hist_dates      = df.index[SEQ_LEN:]

last_60       = scaled[-60:].flatten()
future_prices = predict_future(model, scaler, last_60, n_days=forecast_days)
future_dates  = pd.date_range(
    start=df.index[-1] + timedelta(days=1),
    periods=forecast_days, freq='B'
)

# ── CHART ───────────────────────────────────────────────────
st.markdown('<div class="section-header">📉 Price Chart & Forecast</div>', unsafe_allow_html=True)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    vertical_spacing=0.06, row_heights=[0.75, 0.25])

fig.add_trace(go.Scatter(
    x=df.index[-200:], y=df['Close'].values[-200:],
    name="Actual Price", line=dict(color="#e2e8f0", width=1.8)
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=hist_dates[-200:], y=hist_preds_real[-200:].flatten(),
    name="ML Prediction", line=dict(color="#00ffcc", width=1.5, dash="dot"), opacity=0.85
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=future_dates, y=future_prices,
    name=f"{forecast_days}-Day Forecast",
    line=dict(color="#ff9500", width=2.5),
    mode="lines+markers",
    marker=dict(size=5, color="#ff9500", line=dict(color="#0a0e1a", width=1))
), row=1, col=1)

upper = future_prices * 1.03
lower = future_prices * 0.97
fig.add_trace(go.Scatter(
    x=list(future_dates) + list(future_dates[::-1]),
    y=list(upper) + list(lower[::-1]),
    fill='toself', fillcolor='rgba(255,149,0,0.08)',
    line=dict(color='rgba(255,255,255,0)'),
    name="Confidence Band (±3%)", hoverinfo="skip"
), row=1, col=1)

colors = ['#00ffcc' if df['Close'].values[i] >= df['Close'].values[i-1]
          else '#ff4757' for i in range(1, len(df))]
fig.add_trace(go.Bar(
    x=df.index[-200:], y=df['Volume'].values[-200:],
    name="Volume", marker_color=colors[-200:], opacity=0.5
), row=2, col=1)

fig.update_layout(
    paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
    font=dict(color="#94a3b8", family="Inter"),
    xaxis=dict(
        gridcolor="#0d1b2a", showgrid=True,
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year",  stepmode="backward"),
                dict(step="all", label="All")
            ],
            bgcolor="#0d1b2a", activecolor="#00d4aa",
            bordercolor="#1e3a5f", font=dict(color="#e2e8f0")
        )
    ),
    xaxis2=dict(gridcolor="#0d1b2a", title="Date", showgrid=True),
    yaxis=dict(gridcolor="#0d1b2a", title="Price (₹)", showgrid=True, tickprefix="₹"),
    yaxis2=dict(gridcolor="#0d1b2a", title="Volume", showgrid=False),
    legend=dict(
        bgcolor="rgba(13,27,42,0.9)", bordercolor="#1e3a5f", borderwidth=1,
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
    ),
    height=560, hovermode="x unified",
    margin=dict(l=0, r=0, t=40, b=0)
)
st.plotly_chart(fig, use_container_width=True)

# ── FORECAST TABLE ───────────────────────────────────────────
st.markdown(f'<div class="section-header">📅 {forecast_days}-Day Price Forecast Table</div>',
            unsafe_allow_html=True)
forecast_df = pd.DataFrame({
    "📅 Date": future_dates.strftime("%d %b %Y"),
    "💰 Predicted Price": [f"₹{p:,.2f}" for p in future_prices],
    "📈 Change from Today": [f"{((p-current_price)/current_price*100):+.2f}%" for p in future_prices],
    "🔼 Upper Band (+3%)": [f"₹{p*1.03:,.2f}" for p in future_prices],
    "🔽 Lower Band (-3%)": [f"₹{p*0.97:,.2f}" for p in future_prices],
})
st.dataframe(forecast_df, use_container_width=True, hide_index=True)

# ── FOOTER ───────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ by <strong>Sameer Sahu</strong> · AI/ML Engineer ·
    <a href="YOUR_GITHUB_URL" target="_blank">GitHub</a> ·
    <a href="YOUR_LINKEDIN_URL" target="_blank">LinkedIn</a>
    <br><br>
    ⚠️ Educational project only · Not financial advice · Markets are unpredictable
</div>
""", unsafe_allow_html=True)