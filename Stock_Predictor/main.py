# ==========================================
# STOCK MOVEMENT PREDICTOR v4
# No sklearn dependency
# Cleaner, safer, more realistic backtest
# ==========================================

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import xgboost as xgb

# ----------------------------------
# USER SETTINGS
# ----------------------------------

TICKER = "AAPL"          # Change ticker here
START_DATE = "2019-01-01"
END_DATE = None
TRAIN_SPLIT = 0.8
PLOT_RESULTS = True

# ----------------------------------
# STEP 1 — Download Data
# ----------------------------------

print(f"\nDownloading data for {TICKER}...")

df = yf.download(TICKER, start=START_DATE, end=END_DATE)

if df.empty:
    raise ValueError("No data downloaded. Check ticker or internet connection.")

df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
df.sort_index(inplace=True)

print("Data shape:", df.shape)

# ----------------------------------
# STEP 2 — Feature Engineering
# ----------------------------------

df['Return'] = df['Close'].pct_change()
df['MA5'] = df['Close'].rolling(5).mean()
df['MA20'] = df['Close'].rolling(20).mean()
df['MA_ratio'] = df['MA5'] / df['MA20']
df['Volume_Change'] = df['Volume'].pct_change()
df['Volatility'] = df['Return'].rolling(5).std()

# ----------------------------------
# STEP 3 — Create Target
# ----------------------------------
# 1 = Tomorrow up
# 0 = Tomorrow down

df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

df.dropna(inplace=True)

# ----------------------------------
# STEP 4 — Train/Test Split (Time-based)
# ----------------------------------

features = ['Return', 'MA_ratio', 'Volume_Change', 'Volatility']

X = df[features]
y = df['Target']

split_index = int(len(df) * TRAIN_SPLIT)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print(f"Train size: {X_train.shape}")
print(f"Test size: {X_test.shape}")

# ----------------------------------
# STEP 5 — Logistic Regression
# ----------------------------------

X_train_sm = sm.add_constant(X_train)
X_test_sm = sm.add_constant(X_test)

log_model = sm.Logit(y_train, X_train_sm).fit(disp=False)

log_probs = log_model.predict(X_test_sm)
log_preds = (log_probs > 0.5).astype(int)

# ----------------------------------
# STEP 6 — XGBoost (Native API)
# ----------------------------------

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 4,
    "eta": 0.05,
    "seed": 42
}

xgb_model = xgb.train(params, dtrain, num_boost_round=300)

xgb_probs = xgb_model.predict(dtest)
xgb_preds = (xgb_probs > 0.5).astype(int)

# ----------------------------------
# STEP 7 — Evaluation
# ----------------------------------

def evaluate(preds, name):
    preds = np.array(preds)
    actual = np.array(y_test)

    acc = np.mean(preds == actual)

    tp = np.sum((preds == 1) & (actual == 1))
    fp = np.sum((preds == 1) & (actual == 0))
    fn = np.sum((preds == 0) & (actual == 1))
    tn = np.sum((preds == 0) & (actual == 0))

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print("Confusion Matrix:")
    print(np.array([[tn, fp], [fn, tp]]))

    return acc

log_acc = evaluate(log_preds, "Logistic Regression")
xgb_acc = evaluate(xgb_preds, "XGBoost")

baseline = max(y_test.mean(), 1 - y_test.mean())
print(f"\nBaseline Accuracy (Always Guess Majority): {baseline:.4f}")

# ----------------------------------
# STEP 8 — Realistic Backtest
# ----------------------------------
# IMPORTANT FIX:
# Use prediction at time t to trade return at time t+1
# Avoids lookahead bias

def backtest(predictions, name):
    test_df = df.iloc[split_index:].copy()

    test_df['Prediction'] = predictions
    test_df['Shifted_Prediction'] = test_df['Prediction'].shift(1)

    test_df['Strategy_Return'] = test_df['Return'] * test_df['Shifted_Prediction']
    test_df['Strategy_Return'] = test_df['Strategy_Return'].fillna(0)

    test_df['Cumulative_Strategy'] = (1 + test_df['Strategy_Return']).cumprod()
    test_df['Cumulative_BuyHold'] = (1 + test_df['Return']).cumprod()

    final_strategy = test_df['Cumulative_Strategy'].iloc[-1]
    final_buyhold = test_df['Cumulative_BuyHold'].iloc[-1]

    sharpe = (
        test_df['Strategy_Return'].mean() /
        (test_df['Strategy_Return'].std() + 1e-9)
    ) * np.sqrt(252)
    
    print(f"\n{name} Backtest")
    print("-" * 40)
    print(f"Strategy Return : {(final_strategy - 1) * 100:.2f}%")
    print(f"Buy & Hold      : {(final_buyhold - 1) * 100:.2f}%")
    print(f"Sharpe Ratio    : {sharpe:.2f}")

    if PLOT_RESULTS:
        plt.figure(figsize=(10, 5))
        plt.plot(test_df['Cumulative_Strategy'], label='Strategy')
        plt.plot(test_df['Cumulative_BuyHold'], label='Buy & Hold')
        plt.title(f"{name} vs Buy & Hold ({TICKER})")
        plt.legend()
        plt.grid(True)
        plt.show()

backtest(log_preds, "Logistic Regression")
backtest(xgb_preds, "XGBoost")

print("\nFinished successfully.")