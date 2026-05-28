# 📈 Stock Price Predictor
### Built with LSTM Deep Learning | Python · PyTorch · Streamlit

---

## 🗂️ Project Structure

```
stock-predictor/
│
├── train_model.py     ← Run ONCE to train and save model
├── app.py             ← Streamlit web app (run after training)
├── requirements.txt   ← All dependencies
├── best_model.pth     ← Auto-generated after training
├── scaler.pkl         ← Auto-generated after training
└── README.md
```

---

## 🚀 Step-by-Step Setup Guide

### STEP 1 — Install Python
- Download Python 3.10+ from https://python.org
- During install, CHECK "Add Python to PATH"
- Verify: open terminal → type `python --version`

---

### STEP 2 — Create Project Folder
```bash
mkdir stock-predictor
cd stock-predictor
```
Copy all 3 files (train_model.py, app.py, requirements.txt) into this folder.

---

### STEP 3 — Create Virtual Environment
```bash
python -m venv venv
```
Activate it:
- Windows:  `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

You'll see `(venv)` appear in your terminal. Good.

---

### STEP 4 — Install Dependencies
```bash
pip install -r requirements.txt
```
This installs PyTorch, Streamlit, yfinance, Plotly etc.
Takes 3-5 minutes. Wait for it to finish.

---

### STEP 5 — Train the Model
```bash
python train_model.py
```
This will:
- Download TCS stock data automatically (needs internet)
- Train the LSTM for 100 epochs
- Print loss at every 10 epochs
- Print your ACCURACY at the end ← NOTE THIS FOR RESUME
- Save `best_model.pth` and `scaler.pkl`

Takes 2-5 minutes depending on your computer.

---

### STEP 6 — Launch the Web App
```bash
streamlit run app.py
```
Browser opens automatically at http://localhost:8501
Your app is live!

---

### STEP 7 — Test It
- Enter different tickers: INFY.NS, RELIANCE.NS, HDFCBANK.NS
- Change forecast days in sidebar
- Click Predict Now

---

## 🌐 STEP 8 — Deploy on Streamlit Cloud (FREE)

1. Push code to GitHub:
```bash
git init
git add .
git commit -m "Initial commit - Stock Price Predictor"
git remote add origin https://github.com/YOUR_USERNAME/stock-predictor.git
git push -u origin main
```

2. Go to https://share.streamlit.io
3. Sign in with GitHub
4. Click "New App" → Select your repo → Select app.py
5. Click Deploy
6. Your app is LIVE with a public URL!

---

## 📝 Resume Description (Copy-Paste Ready)

**Stock Price Predictor** | [GitHub Link] | [Live Demo Link]
- Built an LSTM-based deep learning model to predict NSE stock closing prices using 5 years of historical data via yfinance API.
- Achieved **[X]% accuracy (MAPE-based)** on unseen test data with 30-day future forecasting capability.
- Deployed as an interactive Streamlit web app with live data, confidence bands, and forecast tables for any NSE/BSE ticker.

**Technology | Python · PyTorch · LSTM · yfinance · Scikit-learn · Plotly · Streamlit**

---

## ❓ Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: best_model.pth` | Run `python train_model.py` first |
| Ticker not found | Add `.NS` for NSE stocks (e.g. TCS.NS) |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| Slow training | Normal — wait for all 100 epochs |

---

## 💡 Interview Questions You Should Prepare

**Q: Why LSTM for stock prediction?**
A: Stock prices are sequential time-series data. LSTMs have memory (hidden state) that helps them learn long-term dependencies in price patterns — unlike regular neural networks which treat each day independently.

**Q: What is MinMaxScaler and why use it?**
A: It scales data between 0 and 1. LSTMs train faster and more stably on normalized data because large price values (like ₹3000) can cause exploding gradients.

**Q: What is RMSE / MAPE?**
A: RMSE = Root Mean Square Error (in rupees). MAPE = Mean Absolute Percentage Error — we use this for accuracy: Accuracy = 100 - MAPE%.

**Q: What are the limitations of this model?**
A: It can't predict black swan events (COVID crash, regulatory changes). It only learns from historical patterns. Past performance doesn't guarantee future results.

**Q: What is a sequence length of 60?**
A: We use the past 60 trading days (~3 months) to predict the next day's price.
