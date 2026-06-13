# 📈 Ensemble Modelling for Stock Price Direction Prediction
> Indian Stock Market (NSE/BSE) — Binary Classification

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🧠 Project Overview

This project applies **Ensemble Machine Learning** to predict the direction of Indian stock prices (NSE/BSE). Instead of predicting the exact price, the model classifies whether the stock will move **up (1)** or **down/flat (0)** over a 3-day forward window.

> ⚠️ **Disclaimer:** This project is for educational purposes only. It is not financial advice and should not be used for real trading decisions.

---

## 🎯 Problem Statement

Given historical daily OHLCV data of an Indian stock, predict whether the price will rise more than **0.3%** over the next **3 trading days**.

- **Type:** Binary Classification
- **Target:** 1 = Up (>0.3% in 3 days), 0 = Down/Flat
- **Realistic Accuracy Target:** 57–63%

---

## 📁 Project Structure

```
ensemble-stock-prediction/
│
├── data/
│   └── stock_data.csv              # Your raw dataset (not pushed to GitHub)
│
├── Ensemble_Stock_Prediction_Improved.ipynb   # Main notebook
├── requirements.txt                # Python dependencies
├── .gitignore                      # Files to ignore
└── README.md                       # This file
```

---

## 📊 Dataset

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Price` | Closing price |
| `Open` | Opening price |
| `High` | Day's high |
| `Low` | Day's low |
| `Vol.` | Volume (handles K/M/B format) |
| `Change %` | Daily % change |

**Source:** [Investing.com](https://www.investing.com) — Historical Data section of any NSE/BSE stock

---

## 🛠️ Features Engineered

### 1. Trend Features
- SMA (7, 14, 21 day) + Price/SMA ratios
- EMA (7, 14 day) + EMA crossover signal

### 2. Momentum Features
- RSI (14 day)
- MACD + Signal Line + Histogram
- Rate of Change (5, 10 day)
- Lag returns (1, 2, 3, 5 days)

### 3. Volatility Features
- Bollinger Bands (width + position)
- ATR — Average True Range (14 day)
- Rolling Std (7, 14 day)

### 4. Volume Features
- Volume ratio (vs 14-day average)
- OBV — On Balance Volume

### 5. Candlestick Features *(key addition)*
- Candle body size
- Upper & lower wicks
- High-Low range
- Gap (open vs previous close)
- Consecutive candle streak

---

## 🤖 Models Used

| Model | Type |
|---|---|
| Random Forest | Bagging |
| XGBoost | Boosting |
| LightGBM | Boosting |
| Logistic Regression | Linear (baseline) |
| **Soft Voting Ensemble** | Ensemble |
| **Stacking Ensemble** | Ensemble (meta-learner: LR) |

---

## ⚙️ Key Techniques

- **SMOTE** — Handles class imbalance (train set only)
- **Chronological Train/Test Split** — 80/20, no shuffle (prevents lookahead bias)
- **Feature Selection** — Drops low-importance features using RF importances
- **Hyperparameter Tuning** — Shallower trees, slower learning rate, L1/L2 regularization
- **3-day Forward Target** — Reduces daily noise vs next-day prediction

---

## 📈 Evaluation Metrics

- Accuracy
- ROC-AUC Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1)
- 5-Fold Cross Validation

### Backtesting Metrics
- Cumulative Return vs Buy & Hold
- Sharpe Ratio
- Maximum Drawdown
- Win Rate

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/ensemble-stock-prediction.git
cd ensemble-stock-prediction
```

### 2. Create virtual environment
```bash
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your dataset
- Download historical data from [Investing.com](https://www.investing.com)
- Place it in the `data/` folder
- Update the filename in **Step 1** of the notebook:
```python
df = pd.read_csv('data/your_stock_data.csv')
```

### 5. Run the notebook
```bash
jupyter notebook
```
Open `Ensemble_Stock_Prediction_Improved.ipynb` and run all cells top to bottom.

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
imbalanced-learn
jupyter
```

---

## 💡 Why 57–63% Accuracy is Actually Good

Most people expect 90%+ accuracy from ML models. For stock prediction, that's unrealistic:

- Markets are near-random at short horizons (**Efficient Market Hypothesis**)
- Hedge funds with PhD quants and petabytes of data operate at **53–58% accuracy**
- A model that's right **60% of the time**, trading consistently, is genuinely profitable
- What matters beyond accuracy: **Sharpe ratio**, **drawdown**, and **win rate**

---

## 🙋 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [yourlinkedin](https://linkedin.com/in/yourlinkedin)

---

## 📜 License

This project is licensed under the MIT License.
