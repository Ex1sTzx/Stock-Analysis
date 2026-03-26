# 📈 Stock Time-Series Analysis

A **Python + Streamlit** dashboard that forecasts stock prices using a hybrid model:

1. **Exponential domain model** — anchors the long-term trajectory to an assumed market growth rate.
2. **Gaussian Process Regression (GPR)** — learns non-linear residuals with calibrated uncertainty estimates.

Includes a **live market sentiment analyser** powered by VADER NLP and an **AI Data Scientist chat** via OpenRouter.

> ⚠️ **Disclaimer:** For educational purposes only. Not financial advice.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📈 Interactive Price Chart | Plotly chart with 68 % / 99 % confidence bands |
| 🎯 Backtest Metrics | Train/Test MAE & RMSE with delta indicators |
| 💬 AI Chat | Ask an AI analyst about your model results (OpenRouter) |
| 📰 Sentiment Analyser | Real-time news headlines scored with VADER NLP |
| 🖥️ CLI Backtest | Run `scripts/backtest.py` without the web UI |

---

## 📁 Project Structure

```
├── app.py                 # Streamlit dashboard (entry point)
├── src/
│   ├── model.py           # StockAnalyzer — domain + Gaussian Process model
│   └── sentiment.py       # News sentiment fetcher (VADER + RSS)
├── scripts/
│   └── backtest.py        # CLI backtest runner (argparse)
├── .env.example           # API key template
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & enter the project
```bash
git clone <your-repo-url>
cd time-series-analysis-1
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux
```
Open `.env` and add your OpenRouter API key (get one free at [openrouter.ai/keys](https://openrouter.ai/keys)):
```
OPENROUTER_API_KEY=sk-or-v1-...
```
> The app works without a key — the AI chat feature will be disabled.

### 5. Run the dashboard
```bash
streamlit run app.py
```
Opens at **http://localhost:8501**.

---

## 🖥️ CLI Backtest

```bash
python scripts/backtest.py --ticker MSFT --start 2019-01-01 --split 0.7
```

| Flag | Default | Description |
|---|---|---|
| `--ticker` | `AAPL` | Yahoo Finance symbol |
| `--start` | `2018-01-01` | Start date (YYYY-MM-DD) |
| `--split` | `0.65` | Training fraction (0–1) |
| `--length-scale` | `1.2` | GP kernel length scale |
| `--restarts` | `5` | GP optimiser restarts |
| `--no-plot` | off | Skip matplotlib plots |

---

## 🔬 How the Model Works

```
Raw Prices
    │
    ▼
[Exponential Domain Model]  →  long-term growth baseline (7% annual return)
    │
    ▼  residuals = actual − domain
[Gaussian Process Regressor]  →  non-linear residual fit + uncertainty
    │
    ▼
Forecast = domain prediction + GP residual prediction
```

**Key parameters:**
- **Length Scale (L):** Low → fits short-term noise. High → follows macro trend.
- **Optimizer Restarts (N):** More = better fit, slower runtime.
- **Train Split:** Higher = more training data, smaller validation window.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `yfinance` | Historical price data (Yahoo Finance) |
| `scikit-learn` | Gaussian Process Regressor, MinMaxScaler |
| `scipy` | Exponential curve fitting |
| `streamlit` | Web dashboard |
| `plotly` | Interactive charts |
| `openai` | OpenRouter API client |
| `feedparser` + `vaderSentiment` | News sentiment analysis |

---

## 📄 License

MIT — free to use, modify, and distribute with attribution.
