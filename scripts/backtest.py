"""
scripts/backtest.py
Run a historical backtest of the StockAnalyzer model.

Usage
-----
    python scripts/backtest.py
    python scripts/backtest.py --ticker MSFT --start 2019-01-01 --split 0.7

The script downloads data, trains the domain + GP model on the training
portion, predicts on the test portion, and prints error metrics along with
matplotlib visualisations.
"""

import argparse
import sys
import warnings
import logging

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Allow running from project root or scripts/ directory
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from src.model import StockAnalyzer  # noqa: E402

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest the StockAnalyzer model.")
    parser.add_argument("--ticker", default="AAPL", help="Yahoo Finance ticker (default: AAPL)")
    parser.add_argument("--start", default="2018-01-01", help="Start date YYYY-MM-DD (default: 2018-01-01)")
    parser.add_argument("--split", type=float, default=0.65, help="Train fraction 0-1 (default: 0.65)")
    parser.add_argument("--length-scale", type=float, default=1.2, dest="L", help="GP length scale (default: 1.2)")
    parser.add_argument("--restarts", type=int, default=5, dest="N", help="GP optimizer restarts (default: 5)")
    parser.add_argument("--no-plot", action="store_true", help="Skip visualisations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"\n{'='*55}")
    print(f"  Stock Analyzer — Backtest")
    print(f"  Ticker: {args.ticker}  |  Start: {args.start}  |  Split: {args.split:.0%}")
    print(f"{'='*55}\n")

    # ── 1. Download data ──────────────────────────────────────────────
    analyzer = StockAnalyzer()
    time, prices, dates = analyzer.fetch_data(args.ticker, args.start)
    print(f"✓ Downloaded {len(prices):,} trading days")

    # ── 2. Split ──────────────────────────────────────────────────────
    t_train, p_train, t_test, p_test = analyzer.split_data(
        time, prices, split_factor=args.split, backtest=True
    )
    print(f"✓ Train: {len(p_train):,} days  |  Test: {len(p_test):,} days")

    # ── 3. Normalise time ─────────────────────────────────────────────
    scaler = MinMaxScaler()
    t_train_scaled = scaler.fit_transform(t_train.reshape(-1, 1))
    t_test_scaled = scaler.transform(t_test.reshape(-1, 1))

    # ── 4. Train ──────────────────────────────────────────────────────
    print(f"⏳ Training model (L={args.L}, N={args.N}) — this may take 30-60 s …")
    forecast, sigma, _ = analyzer.fit(t_train_scaled, p_train, length_scale=args.L, n_restarts=args.N)
    print("✓ Model trained")

    # ── 5. Predict ────────────────────────────────────────────────────
    forecast_test, sigma_test, _ = analyzer.predict(t_test_scaled)
    print("✓ Predictions complete")

    # ── 6. Metrics ────────────────────────────────────────────────────
    err_train = p_train - forecast
    err_test = p_test - forecast_test

    mae_train = np.mean(np.abs(err_train))
    mae_test = np.mean(np.abs(err_test))
    rmse_train = np.sqrt(np.mean(err_train**2))
    rmse_test = np.sqrt(np.mean(err_test**2))

    print(f"\n{'─'*45}")
    print(f"  {'Metric':<20} {'Train':>10} {'Test':>10}")
    print(f"{'─'*45}")
    print(f"  {'MAE ($)':20} {mae_train:>10.2f} {mae_test:>10.2f}")
    print(f"  {'RMSE ($)':20} {rmse_train:>10.2f} {rmse_test:>10.2f}")
    print(f"{'─'*45}\n")

    if args.no_plot:
        print("✓ Backtest complete (plots skipped).")
        return

    # ── 7. Plots ──────────────────────────────────────────────────────
    # Price action + confidence bands
    analyzer.plot_results(
        t_train, forecast, sigma,
        t_test, forecast_test, sigma_test,
        time, prices, args.ticker,
    )
    plt.suptitle(f"{args.ticker} — Backtest (train {args.split:.0%} / test {1 - args.split:.0%})", fontsize=13)
    plt.tight_layout()
    plt.show()

    # Residual histograms
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, err, label, color in zip(
        axes,
        [err_train, err_test],
        ["Training Residuals", "Test Residuals"],
        ["steelblue", "darkorange"],
    ):
        ax.hist(err, bins=30, alpha=0.75, color=color, edgecolor="white")
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
        mae = np.mean(np.abs(err))
        ax.set_title(f"{label}  (MAE: ${mae:.2f})", fontsize=12)
        ax.set_xlabel("Error (USD)")
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(f"{args.ticker} — Residual Distributions", fontsize=13)
    plt.tight_layout()
    plt.show()

    print("✓ Backtest complete.")


if __name__ == "__main__":
    main()
