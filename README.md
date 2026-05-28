# 📈 Stock Price Predictor

> Predict NSE/BSE stock prices using Machine Learning with 30-day future forecasting — deployed as a live web app.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-green?logo=streamlit)](YOUR_STREAMLIT_URL)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🔥 Live Demo
👉 **[Click here to open the app](https://stockpricepridictor-sk.streamlit.app/)**

---

## 📌 What This Project Does

This app takes any Indian stock ticker (like TCS, Infosys, Reliance),
fetches 5 years of historical price data, trains a machine learning model,
and predicts the next 30 days of stock prices — all displayed in a
beautiful interactive dashboard.

---

## ✨ Features

- 📊 Live stock data via **yfinance API** (no manual download needed)
- 🧠 **Gradient Boosting ML model** trained on 5 years of historical data
- 📅 **30-day future price forecast** with confidence bands
- 🇮🇳 Works with **any NSE/BSE ticker** (TCS.NS, RELIANCE.NS, INFY.NS etc.)
- 📉 Interactive charts — Actual vs Predicted vs Forecast
- 🌐 Fully deployed and live on **Streamlit Cloud**

---

## 🛠️ Tech Stack

| What | Tool Used |
|---|---|
| Language | Python |
| ML Model | Gradient Boosting (Scikit-learn) |
| Stock Data | yfinance API |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly |
| Web App | Streamlit |
| Deployment | Streamlit Cloud |

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Model | Gradient Boosting Regressor |
| Training Data | 5 years NSE historical data |
| Sequence Length | 60 trading days |
| Accuracy | **95.90%** |
| RMSE | **₹185.57** |

---

## 🗂️ Project Structure

```
stock-price-predictor/
│
├── app.py                 ← Streamlit web app
├── train_model.py         ← Model training script
├── requirements.txt       ← Python dependencies
├── packages.txt           ← Linux system dependencies for Streamlit Cloud
├── best_model.pkl         ← Trained ML model (auto-generated)
├── scaler.pkl             ← Data scaler (auto-generated)
└── README.md
```

---

## 🚀 Run This Project Locally

**Step 1 — Clone the repo**
```bash
git clone https://github.com/sameersahu1/Stock-Price-Predictor.git
cd stock-price-predictor
```

**Step 2 — Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**Step 3 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 4 — Train the model**
```bash
python train_model.py
```
This downloads data, trains the model, and prints your accuracy score.

**Step 5 — Run the app**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` 🎉

---

## 📈 Supported Indian Stocks

| Company | Ticker |
|---|---|
| Tata Consultancy Services | TCS.NS |
| Infosys | INFY.NS |
| Reliance Industries | RELIANCE.NS |
| HDFC Bank | HDFCBANK.NS |
| Wipro | WIPRO.NS |
| Bajaj Finance | BAJFINANCE.NS |

---

## 🧠 How The Model Works

```
Enter stock ticker
      ↓
yfinance fetches 5 years of closing prices
      ↓
MinMaxScaler normalizes data between 0 and 1
      ↓
Sequences of 60 days created as model input
      ↓
Gradient Boosting predicts next day price
      ↓
Predictions converted back to real rupee values
      ↓
Plotly displays actual vs predicted + 30 day forecast
```

---

## 👨‍💻 About The Developer

**Sameer Sahu**
AI/ML Engineer | Python · Scikit-learn · Streamlit · Deep Learning

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/sameer-sahu-2888221b0/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/sameersahu1)

---

## ⚠️ Disclaimer

This project is built for **educational and portfolio purposes only.**
Stock price predictions are not financial advice.
Markets are unpredictable — always do your own research before investing.