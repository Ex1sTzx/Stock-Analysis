# Refactoring Plan: Stock Time-Series Analysis

A Python + Streamlit project that combines exponential domain modeling with Gaussian Process Regression to forecast stock prices, complemented by a live market sentiment analyzer.

## ⚠️ User Review Required

> [!CAUTION]
> **Live API key exposed in [.env](file:///c:/Python%20Programming/time-series-analysis-1/.env):** `OPENROUTER_API_KEY` currently contains a real secret key. It will be **replaced with a placeholder** in `.env.example` and the live [.env](file:///c:/Python%20Programming/time-series-analysis-1/.env) will be added to `.gitignore` so it is never committed.

> [!WARNING]
> **Files to delete:** The following scripts are original author demo/legacy code and will be removed:
> - [RUN_Stock-Forecast.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Stock-Forecast.py) — monolithic demo using NeuralProphet (not used in the app)
> - [RUN_Stock_historic_TSA.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Stock_historic_TSA.py) — legacy evaluation script
> - [RUN_Pred-optimization.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Pred-optimization.py) — separate portfolio optimization demo
> - [app_test.py](file:///c:/Python%20Programming/time-series-analysis-1/app_test.py) — incomplete scratch/debug file

---

## Proposed Changes

### 1. Security & Environment

#### [MODIFY] [.env](file:///c:/Python%20Programming/time-series-analysis-1/.env) — Redact live API key → replace with placeholder
#### [NEW] `.env.example` — Template for required env vars
#### [NEW] `.gitignore` — Prevent secrets, venv, and build artefacts from being committed

---

### 2. Project Structure (New Layout)

```
time-series-analysis-1/
├── app.py                  # Streamlit entry point (cleaned up)
├── src/
│   ├── model.py            # Stock_Analysis class (renamed from Stock_TSA.py)
│   └── sentiment.py        # AI sentiment logic (extracted from app.py)
├── scripts/
│   └── backtest.py         # usecase_backtest.py (cleaned, renamed)
├── .env                    # Local secrets (gitignored)
├── .env.example            # Template
├── .gitignore
├── requirements.txt        # Pinned dependencies
└── README.md               # Complete rewrite
```

#### [DELETE] [Stock_TSA.py](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py) → replaced by `src/model.py`
#### [DELETE] [usecase_backtest.py](file:///c:/Python%20Programming/time-series-analysis-1/usecase_backtest.py) → replaced by `scripts/backtest.py`
#### [DELETE] [RUN_Stock-Forecast.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Stock-Forecast.py)
#### [DELETE] [RUN_Stock_historic_TSA.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Stock_historic_TSA.py)
#### [DELETE] [RUN_Pred-optimization.py](file:///c:/Python%20Programming/time-series-analysis-1/RUN_Pred-optimization.py)
#### [DELETE] [app_test.py](file:///c:/Python%20Programming/time-series-analysis-1/app_test.py)
#### [NEW] `src/__init__.py`
#### [NEW] `src/model.py` — [Stock_Analysis](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#52-374) class, cleaned and documented
#### [NEW] `src/sentiment.py` — extracted sentiment logic
#### [NEW] `scripts/backtest.py` — cleaned backtest runner
#### [MODIFY] [app.py](file:///c:/Python%20Programming/time-series-analysis-1/app.py) — Import from `src/`, clean up layout
#### [MODIFY] [requirements.txt](file:///c:/Python%20Programming/time-series-analysis-1/requirements.txt) — Remove FinQuant (not used in app), add feedparser, vaderSentiment, plotly, openai, python-dotenv, streamlit
#### [NEW] [README.md](file:///c:/Python%20Programming/time-series-analysis-1/README.md) — Complete rewrite

---

### 3. Code Changes

#### `src/model.py` (was [Stock_TSA.py](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py))
- Remove 30-line license header block → replace with a clean 3-line docstring
- Rename class: [Stock_Analysis](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#52-374) → `StockAnalyzer` (PEP8 / cleaner)
- Rename method: [obtain_timeseries](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#64-100) → `fetch_data`
- Rename method: [conduct_train_test_split](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#103-151) → `split_data`
- Rename method: [fit_ForecastMdl](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#183-233) → [fit](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#183-233)
- Rename method: [pred_ForecastMdl](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#236-262) → `predict`
- Rename method: [vis_results](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#264-296) → `plot_results`
- Remove [optimize_pf](file:///c:/Python%20Programming/time-series-analysis-1/Stock_TSA.py#300-374) method (portfolio optimization — unused in app, in separate deleted script)
- Remove `__main__` block (not needed)
- Add `logging` instead of bare `print`

#### `src/sentiment.py` (extracted from [app.py](file:///c:/Python%20Programming/time-series-analysis-1/app.py))
- Move all RSS + VADER logic (lines 333–428) into a `get_sentiment(ticker)` function
- Return structured dict instead of rendering directly
- Add try/except and logging

#### [app.py](file:///c:/Python%20Programming/time-series-analysis-1/app.py)
- Import from `src.model` and `src.sentiment`
- Clean up inline comments and remove redundant `try/except Exception` bare catches
- Use `st.cache_data` decoration for data fetching to avoid re-downloads on every rerun
- Remove unused imports

---

## Verification Plan

### Automated
```bash
# App starts without error
streamlit run app.py

# Backtest script runs
python scripts/backtest.py
```

### Manual Verification
- App loads at `http://localhost:8501`
- Enter AAPL ticker, click **Run Analysis** → chart renders
- AI chat popover opens (requires [.env](file:///c:/Python%20Programming/time-series-analysis-1/.env) key)
- Sentiment section loads news headlines
- `scripts/backtest.py` prints performance metrics
