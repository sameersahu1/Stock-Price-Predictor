# ============================================================
# FILE 2: app.py
# Run this to launch the web app
# Command: streamlit run app.py
# ============================================================

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pickle
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# ── CUSTOM CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; color: #ffffff; }
    .metric-card {
        background: #1e2130;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #2d3250;
    }
    .metric-value { font-size: 28px; font-weight: bold; color: #00d4aa; }
    .metric-label { font-size: 13px; color: #888; margin-top: 4px; }
    h1 { color: #ffffff !important; }
    .stButton button {
        background: linear-gradient(135deg, #00d4aa, #0099ff);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 30px;
        font-weight: bold;
        font-size: 16px;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ── LSTM MODEL CLASS (same as train_model.py) ───────────────
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, output_size=1):
        super(StockLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ── LOAD MODEL & SCALER ─────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        model = StockLSTM()
        model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
        model.eval()
        return model, scaler
    except FileNotFoundError:
        return None, None


# ── FETCH LIVE DATA ─────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_data(ticker, period="2y"):
    df = yf.download(ticker, period=period)
    return df[['Close', 'Open', 'High', 'Low', 'Volume']].dropna()


# ── PREDICT FUTURE (30 days) ────────────────────────────────
def predict_future(model, scaler, last_60_days, n_days=30):
    model.eval()
    predictions = []
    input_seq = last_60_days.copy()

    for _ in range(n_days):
        x = torch.FloatTensor(input_seq[-60:]).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            pred = model(x).item()
        predictions.append(pred)
        input_seq = np.append(input_seq, pred)

    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()


# ── MAIN APP ────────────────────────────────────────────────
st.title("📈 Stock Price Predictor")
st.markdown("*Powered by LSTM Deep Learning · Built by Sameer Sahu*")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input("Stock Ticker", value="TCS.NS",
    help="NSE stocks: add .NS (e.g. RELIANCE.NS, INFY.NS, HDFC.NS)")
forecast_days = st.sidebar.slider("Forecast Days", 7, 60, 30)

popular = st.sidebar.expander("Popular Indian Stocks")
popular.write("""
- **TCS.NS** — Tata Consultancy
- **INFY.NS** — Infosys
- **RELIANCE.NS** — Reliance Industries
- **HDFCBANK.NS** — HDFC Bank
- **WIPRO.NS** — Wipro
- **BAJFINANCE.NS** — Bajaj Finance
""")

predict_btn = st.sidebar.button("🚀 Predict Now")

# Load model
model, scaler = load_model_and_scaler()

if model is None:
    st.error("⚠️ Model not found! Please run `python train_model.py` first.")
    st.code("python train_model.py", language="bash")
    st.stop()

if predict_btn or True:  # Auto-load on start
    with st.spinner(f"Fetching data for {ticker}..."):
        try:
            df = fetch_data(ticker)
        except Exception as e:
            st.error(f"Could not fetch data for '{ticker}'. Check the ticker symbol.")
            st.stop()

    # ── METRICS ROW ─────────────────────────────────────────
    current_price = float(df['Close'].iloc[-1].item() if hasattr(df['Close'].iloc[-1], 'item') else df['Close'].iloc[-1])
    prev_price    = float(df['Close'].iloc[-2].item() if hasattr(df['Close'].iloc[-2], 'item') else df['Close'].iloc[-2])
    change        = current_price - prev_price
    change_pct    = (change / prev_price) * 100
    high_52w = float(df['Close'].values[-252:].max())
    low_52w  = float(df['Close'].values[-252:].min())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">₹{current_price:,.2f}</div>
            <div class="metric-label">Current Price</div></div>""", unsafe_allow_html=True)
    with col2:
        color = "#00d4aa" if change >= 0 else "#ff4444"
        arrow = "▲" if change >= 0 else "▼"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{color}">{arrow} {change_pct:.2f}%</div>
            <div class="metric-label">Today's Change</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">₹{high_52w:,.2f}</div>
            <div class="metric-label">52-Week High</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">₹{low_52w:,.2f}</div>
            <div class="metric-label">52-Week Low</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── PREDICT ─────────────────────────────────────────────
    close_prices = df['Close'].values.reshape(-1, 1)
    scaled_prices = scaler.transform(close_prices)

    # Historical predictions (test on last 20% of data)
    SEQ_LEN = 60
    X_all, y_all = [], []
    for i in range(SEQ_LEN, len(scaled_prices)):
        X_all.append(scaled_prices[i-SEQ_LEN:i, 0])
        y_all.append(scaled_prices[i, 0])

    X_tensor = torch.FloatTensor(np.array(X_all)).unsqueeze(-1)
    with torch.no_grad():
        hist_preds = model(X_tensor).numpy()

    hist_preds_real = scaler.inverse_transform(hist_preds)
    hist_dates = df.index[SEQ_LEN:]

    # Future predictions
    last_60 = scaled_prices[-60:].flatten()
    future_prices = predict_future(model, scaler, last_60, n_days=forecast_days)
    last_date = df.index[-1]
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=forecast_days,
        freq='B'  # Business days only
    )

    # ── MAIN CHART ──────────────────────────────────────────
    fig = go.Figure()

    # Actual prices
    fig.add_trace(go.Scatter(
        x=df.index[-200:], y=df['Close'].values[-200:],
        name="Actual Price",
        line=dict(color="#ffffff", width=1.5),
        opacity=0.9
    ))

    # Historical model predictions
    fig.add_trace(go.Scatter(
        x=hist_dates[-200:], y=hist_preds_real[-200:].flatten(),
        name="Model Prediction (Historical)",
        line=dict(color="#00d4aa", width=1.5, dash="dot"),
        opacity=0.8
    ))

    # Future forecast
    fig.add_trace(go.Scatter(
        x=future_dates, y=future_prices,
        name=f"{forecast_days}-Day Forecast",
        line=dict(color="#ff9500", width=2.5),
        mode="lines+markers",
        marker=dict(size=4)
    ))

    # Confidence band around forecast
    upper = future_prices * 1.03
    lower = future_prices * 0.97
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill='toself',
        fillcolor='rgba(255,149,0,0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        name="Confidence Band (±3%)",
        showlegend=True
    ))

    fig.update_layout(
        title=f"{ticker} — Price Prediction with {forecast_days}-Day Forecast",
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="#ffffff"),
        xaxis=dict(gridcolor="#1e2130", title="Date"),
        yaxis=dict(gridcolor="#1e2130", title="Price (₹)"),
        legend=dict(bgcolor="#1e2130", bordercolor="#2d3250"),
        height=500,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── FORECAST TABLE ──────────────────────────────────────
    st.subheader(f"📅 {forecast_days}-Day Price Forecast")
    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%d %b %Y"),
        "Predicted Price (₹)": [f"₹{p:,.2f}" for p in future_prices],
        "Change from Today": [f"{((p-current_price)/current_price*100):+.2f}%" for p in future_prices]
    })
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    # ── DISCLAIMER ──────────────────────────────────────────
    st.info("⚠️ **Disclaimer:** This is an educational ML project. Predictions are not financial advice. Stock markets are inherently unpredictable.")
