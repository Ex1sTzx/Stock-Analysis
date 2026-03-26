"""
app.py — Streamlit entry point for the Stock Time-Series Analysis dashboard.
Run with: streamlit run app.py
"""

import logging
import os
import re
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler

from src.model import StockAnalyzer
from src.sentiment import fetch_sentiment

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)

# ── Environment ────────────────────────────────────────────────────────────────
# override=True ensures updated .env values are picked up after Streamlit hot-reloads
load_dotenv(find_dotenv(usecwd=True), override=True)
_raw_key = os.getenv("OPENROUTER_API_KEY", "")
_api_key = _raw_key if (_raw_key and not _raw_key.startswith("your_")) else ""

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1 { font-family: 'Inter', sans-serif; font-weight: 700; }
    h2, h3 { font-family: 'Inter', sans-serif; color: #e0e0e0; }
    .stButton>button {
        width: 100%; border-radius: 8px;
        background-color: #4F46E5; color: white;
        font-weight: 600; transition: all 0.2s ease;
    }
    .stButton>button:hover { background-color: #4338CA; transform: translateY(-1px); }
    div[data-testid="stMetricValue"] { font-size: 2.2rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper: render AI message (strips <think> blocks into expanders) ───────────
def _render_ai_message(content: str) -> None:
    parts = re.split(r"(<think>.*?</think>)", content, flags=re.DOTALL)
    for part in parts:
        if part.startswith("<think>") and part.endswith("</think>"):
            inner = part[7:-8].strip()
            if inner:
                with st.expander("🤔 View AI Thinking Process"):
                    st.markdown(f"*{inner}*")
        elif part.strip():
            st.markdown(part.strip())


# ── AI Chat component ──────────────────────────────────────────────────────────
@st.fragment
def ai_chat(system_context: str) -> None:
    st.markdown("##### 💡 Ask the AI Data Scientist")

    if not _api_key:
        st.warning("⚠️ **Missing API Key:** Add your `OPENROUTER_API_KEY` to `.env`.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            _render_ai_message(msg["content"])

    if prompt := st.chat_input("E.g., Why did the model diverge?"):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        history = [{"role": "system", "content": system_context}]
        history.extend({"role": m["role"], "content": m["content"]} for m in st.session_state.messages)

        try:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=_api_key)
            with st.spinner("Analysing …"):
                completion = client.chat.completions.create(
                    model="nvidia/nemotron-3-super-120b-a12b:free",
                    messages=history,
                )
            response = completion.choices[0].message.content
            with st.chat_message("assistant"):
                _render_ai_message(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        except Exception as exc:
            st.error(f"AI chat error: {exc}")


# ── Data fetching (cached to avoid re-downloading on every Streamlit rerun) ────
@st.cache_data(show_spinner=False)
def load_stock_data(ticker: str, start: str) -> tuple:
    analyzer = StockAnalyzer()
    return analyzer.fetch_data(ticker, start)


# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════

st.title("📈 Stock Time-Series Analysis")
st.markdown("**Domain modeling + Gaussian Process Regression** for stock price forecasting.")
st.markdown("---")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    ticker = st.text_input(
        "Ticker Symbol",
        value="AAPL",
        help="Yahoo Finance ticker — e.g. AAPL, TSLA, BTC-USD, ^NDX",
    )
    start_date = st.date_input(
        "Start Date",
        value=pd.to_datetime("2018-01-01"),
        format="YYYY-MM-DD",
    )

    st.markdown("---")
    st.subheader("Model Parameters")
    L = st.slider("Length Scale (L)", 0.1, 3.0, 1.2, 0.1,
                  help="GP RBF kernel length scale. Higher → smoother curve.")
    N = st.slider("Optimizer Restarts (N)", 1, 10, 5,
                  help="Larger values improve GP fit quality but increase runtime.")

    st.markdown("---")
    st.subheader("Backtest Settings")
    split_factor = st.slider("Train Fraction", 0.5, 0.9, 0.65, 0.05,
                             help="Fraction of historical data used for training.")

    run_analysis = st.button("🚀 Run Analysis")

    st.markdown("---")
    st.caption("⚠️ For educational purposes only. Not financial advice.")


# ── Main ───────────────────────────────────────────────────────────────────────
if not run_analysis:
    st.info("👈 Configure your settings in the sidebar and click **Run Analysis**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 1️⃣ Domain Rules")
        st.markdown(
            "An exponential growth curve anchored to a 7 % annual return captures the long-term market baseline."
        )
    with col2:
        st.markdown("### 2️⃣ Probabilistic AI")
        st.markdown(
            "Gaussian Process Regression learns non-linear residuals the domain model cannot explain."
        )
    with col3:
        st.markdown("### 3️⃣ Real-World Backtesting")
        st.markdown(
            "The model is validated against a withheld portion of historical data to measure forecast accuracy."
        )

else:
    # ── Step 1: Fetch data ────────────────────────────────────────────
    with st.spinner(f"Downloading {ticker} data …"):
        try:
            time, prices, dates = load_stock_data(ticker, start_date.strftime("%Y-%m-%d"))
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    current_price = float(prices[-1])
    start_price = float(prices[0])
    pct_change = (current_price - start_price) / start_price * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${current_price:,.2f}", f"{pct_change:+.1f}% total")
    col2.metric("Trading Days", f"{len(prices):,}")
    col3.metric("Training Days", f"{int(len(prices) * split_factor):,}")
    col4.metric("Test Days", f"{len(prices) - int(len(prices) * split_factor):,}")
    st.markdown("---")

    # ── Step 2: Train & predict ───────────────────────────────────────
    with st.spinner("Training model — this may take 30-60 seconds …"):
        analyzer = StockAnalyzer()
        t_train, p_train, t_test, p_test = analyzer.split_data(
            time, prices, split_factor=split_factor, backtest=True
        )

        scaler = MinMaxScaler()
        t_train_sc = scaler.fit_transform(t_train.reshape(-1, 1))
        t_test_sc = scaler.transform(t_test.reshape(-1, 1))

        forecast, sigma, _ = analyzer.fit(t_train_sc, p_train, length_scale=L, n_restarts=N)
        forecast_test, sigma_test, _ = analyzer.predict(t_test_sc)

    # ── Step 3: Interactive chart ─────────────────────────────────────
    try:
        x_train = pd.to_datetime(dates[t_train.astype(int)])
        x_test = pd.to_datetime(dates[t_test.astype(int)])
        x_all = pd.to_datetime(dates)
    except Exception:
        x_train, x_test, x_all = t_train, t_test, time

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_all, y=prices, mode="lines",
                             name="Actual Price", line=dict(color="#94a3b8", width=1), opacity=0.5))

    for x, fc, sig, color, name in [
        (x_train, forecast, sigma, "rgba(0,0,255,0.1)", "99% CI (Train)"),
        (x_test, forecast_test, sigma_test, "rgba(255,165,0,0.15)", "99% CI (Test)"),
    ]:
        fig.add_trace(go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([fc + 3 * sig, (fc - 3 * sig)[::-1]]),
            fill="toself", fillcolor=color,
            line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name=name,
        ))

    fig.add_trace(go.Scatter(x=x_train, y=forecast, mode="lines",
                             name="Model Fit (Train)", line=dict(color="royalblue", width=2)))
    fig.add_trace(go.Scatter(x=x_test, y=forecast_test, mode="lines",
                             name="Forecast (Test)", line=dict(color="#f59e0b", width=2, dash="dashdot")))

    fig.update_layout(
        title=f"{ticker} — Domain + GP Model",
        xaxis_title="Date", yaxis_title="Price (USD)",
        template="plotly_dark", hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=40, r=40, t=60, b=40), height=600,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Step 4: Performance metrics ───────────────────────────────────
    st.markdown("---")
    st.subheader("🎯 Model Performance (Backtest)")

    err_train = p_train - forecast
    err_test = p_test - forecast_test
    mae_train, mae_test = np.mean(np.abs(err_train)), np.mean(np.abs(err_test))
    rmse_train = np.sqrt(np.mean(err_train**2))
    rmse_test = np.sqrt(np.mean(err_test**2))

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Train MAE", f"${mae_train:.2f}", help="Mean Absolute Error on training data (in-sample)")
    mc2.metric("Train RMSE", f"${rmse_train:.2f}", help="Root Mean Square Error on training data")
    mc3.metric("Test MAE", f"${mae_test:.2f}", delta=f"{mae_test - mae_train:+.2f} vs train", delta_color="inverse", help="MAE on held-out test data (out-of-sample)")
    mc4.metric("Test RMSE", f"${rmse_test:.2f}", delta=f"{rmse_test - rmse_train:+.2f} vs train", delta_color="inverse", help="RMSE on held-out test data")

    # ── Step 5: Residual histograms ───────────────────────────────────
    st.markdown("#### Residual Distributions")
    fig2 = make_subplots(rows=1, cols=2, subplot_titles=("Training Residuals", "Test Residuals"))
    fig2.add_trace(go.Histogram(x=err_train, name="Train", marker_color="royalblue",
                                opacity=0.7, nbinsx=30), row=1, col=1)
    fig2.add_trace(go.Histogram(x=err_test, name="Test", marker_color="darkorange",
                                opacity=0.7, nbinsx=30), row=1, col=2)
    fig2.add_vline(x=0, line_dash="dash", line_color="red", row=1, col=1)
    fig2.add_vline(x=0, line_dash="dash", line_color="red", row=1, col=2)
    fig2.update_layout(template="plotly_dark", showlegend=False, height=380)
    st.plotly_chart(fig2, use_container_width=True)

    # ── Step 6: AI Chat ───────────────────────────────────────────────
    system_context = f"""
You are a senior quantitative analyst helping a user understand their Time-Series Analysis model results.

Stock: {ticker}
Period: {start_date} to today
Current price: ${current_price:.2f}
GP length scale: {L}  |  optimizer restarts: {N}
Split: {split_factor:.0%} train / {1-split_factor:.0%} test

Training  → MAE: ${mae_train:.2f}  |  RMSE: ${rmse_train:.2f}
Test      → MAE: ${mae_test:.2f}  |  RMSE: ${rmse_test:.2f}

Rules:
- If test error >> train error → explain overfitting risk.
- If length scale is very small → model is fitting noise.
- Keep answers concise and suitable for someone learning ML.
""".strip()

    with st.popover("💬 Open AI Data Scientist Chat", use_container_width=True):
        ai_chat(system_context)

    # ── Step 7: Sentiment ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🤖 Market Sentiment Analyser")
    st.markdown(f"Real-time news headlines for **{ticker}** scored with VADER NLP.")

    with st.spinner("Fetching headlines …"):
        report = fetch_sentiment(ticker)

    if report.error:
        st.warning(f"Sentiment unavailable: {report.error}")
    else:
        col_news, col_gauge = st.columns([2, 1])

        with col_news:
            for h in report.headlines:
                st.markdown(f"{h.emoji} [{h.title}]({h.link}) *(score: {h.compound:+.2f})*")

        with col_gauge:
            st.markdown("##### Overall Sentiment")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=report.average_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Market Mood", "font": {"size": 18, "color": "white"}},
                gauge={
                    "axis": {"range": [-1, 1]},
                    "bar": {"color": "white", "thickness": 0.2},
                    "steps": [
                        {"range": [-1, -0.1], "color": "rgba(255,99,71,0.7)"},
                        {"range": [-0.1, 0.1], "color": "rgba(200,200,200,0.35)"},
                        {"range": [0.1, 1], "color": "rgba(46,204,113,0.7)"},
                    ],
                },
            ))
            gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=280, margin=dict(l=15, r=15, t=50, b=15),
            )
            st.plotly_chart(gauge, use_container_width=True)

            label_map = {"Bullish": st.success, "Bearish": st.error, "Neutral": st.info}
            label_map[report.label](f"Sentiment: **{report.label}** ({report.average_score:+.3f})")

    st.success("✅ Analysis complete!")
