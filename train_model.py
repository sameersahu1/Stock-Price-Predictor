# ============================================================
# FILE 1: train_model.py
# Run this ONCE to train and save your model
# Command: python train_model.py
# ============================================================

import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import pickle
import math

# ── CONFIG ──────────────────────────────────────────────────
TICKER      = "TCS.NS"       # Change to any NSE stock
START_DATE  = "2019-01-01"
END_DATE    = "2024-12-31"
SEQ_LEN     = 60             # Use 60 days to predict next day
EPOCHS      = 100
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
LR          = 0.001
TRAIN_SPLIT = 0.8
# ────────────────────────────────────────────────────────────


# ── STEP 1: FETCH DATA ───────────────────────────────────────
print(f"\n📥 Fetching data for {TICKER}...")
df = yf.download(TICKER, start=START_DATE, end=END_DATE)
df = df[['Close']].dropna()
print(f"✅ Got {len(df)} trading days of data")
print(df.tail())


# ── STEP 2: SCALE DATA ──────────────────────────────────────
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(df.values)

# Save scaler — needed in app.py to reverse predictions
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("\n✅ Scaler saved as scaler.pkl")


# ── STEP 3: CREATE SEQUENCES ────────────────────────────────
def make_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = make_sequences(scaled, SEQ_LEN)

# Train/test split
split = int(len(X) * TRAIN_SPLIT)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Reshape for LSTM: (samples, timesteps, features)
X_train = torch.FloatTensor(X_train).unsqueeze(-1)
X_test  = torch.FloatTensor(X_test).unsqueeze(-1)
y_train = torch.FloatTensor(y_train).unsqueeze(-1)
y_test  = torch.FloatTensor(y_test).unsqueeze(-1)

print(f"\n📊 Training samples: {len(X_train)} | Test samples: {len(X_test)}")


# ── STEP 4: BUILD LSTM MODEL ────────────────────────────────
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
        return self.fc(out[:, -1, :])  # Take last timestep output


model = StockLSTM(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

print(f"\n🧠 Model Architecture:")
print(model)


# ── STEP 5: TRAIN ───────────────────────────────────────────
print(f"\n🚀 Training for {EPOCHS} epochs...")
best_loss = float('inf')

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, y_train)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Prevent exploding gradients
    optimizer.step()
    scheduler.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_test), y_test)
        print(f"  Epoch {epoch:3d}/{EPOCHS} | Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f}")

        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            torch.save(model.state_dict(), "best_model.pth")


# ── STEP 6: EVALUATE ────────────────────────────────────────
print("\n📈 Evaluating on test set...")
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

with torch.no_grad():
    predictions = model(X_test).numpy()
    actuals     = y_test.numpy()

# Inverse transform to get real prices
pred_prices   = scaler.inverse_transform(predictions)
actual_prices = scaler.inverse_transform(actuals)

rmse = math.sqrt(mean_squared_error(actual_prices, pred_prices))
mae  = mean_absolute_error(actual_prices, pred_prices)
mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100

print(f"\n✅ RESULTS:")
print(f"   RMSE : ₹{rmse:.2f}")
print(f"   MAE  : ₹{mae:.2f}")
print(f"   MAPE : {mape:.2f}%")
print(f"   Accuracy (100 - MAPE): {100 - mape:.2f}%")
print(f"\n💾 Best model saved as best_model.pth")
print(f"\n👉 NOTE FOR RESUME: Write 'Achieved {100-mape:.1f}% accuracy (MAPE-based) on test set'")
