# 📈 Stock Movement Predictor v4

A machine learning-based stock direction predictor that compares **Logistic Regression** and **XGBoost**, performs realistic backtesting, and benchmarks results against a Buy & Hold strategy.

This version avoids `sklearn`, uses a proper time-based split (no data leakage), and implements a lookahead-safe backtest.

---

## 🚀 Overview

This script:

1. Downloads historical stock data using `yfinance`
2. Engineers technical features
3. Trains two models:
   - Logistic Regression (`statsmodels`)
   - XGBoost (native API)
4. Evaluates classification performance
5. Runs a realistic backtest
6. Compares results to Buy & Hold
7. Calculates Sharpe Ratio

It predicts:

> Will tomorrow’s closing price be higher than today’s?

---

## 🧠 Models Used

### Logistic Regression
- Linear probabilistic classifier
- Interpretable coefficients
- Outputs probability of price increase

### XGBoost
- Gradient boosting decision trees
- Captures non-linear patterns
- Typically more powerful but less interpretable

---

## 📊 Feature Engineering

The model uses the following engineered features:

| Feature | Description |
|----------|-------------|
| Return | Daily percentage return |
| MA5 | 5-day moving average |
| MA20 | 20-day moving average |
| MA_ratio | MA5 / MA20 |
| Volume_Change | Daily volume percent change |
| Volatility | 5-day rolling standard deviation of returns |

---

## 🎯 Target Variable

Binary classification:

- `1` → Tomorrow closes higher  
- `0` → Tomorrow closes lower  

Created using:

```python
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
