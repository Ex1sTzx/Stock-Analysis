"""
src/model.py
Core time-series analysis model combining exponential domain modeling
with Gaussian Process Regression for stock price forecasting.
"""

import logging
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class StockAnalyzer:
    """
    Models and forecasts stock price time series using a two-stage approach:

    1. **Domain model** — exponential growth curve captures long-term market
       behavior based on an assumed annual return rate (default 7 %).
    2. **Data-driven model** — Gaussian Process Regression learns the
       residuals that the domain model cannot explain.

    Disclaimer: This tool is for educational purposes only.
    No responsibility is taken for trading or investment decisions made
    using outputs from this model.

    Example
    -------
    >>> analyzer = StockAnalyzer()
    >>> time, prices, dates = analyzer.fetch_data("AAPL", "2020-01-01")
    """

    # Default assumed annual market return (7 % following Robert Shiller)
    DEFAULT_ANNUAL_RETURN: float = 1.07

    def __init__(self, annual_return: float | None = None):
        """
        Parameters
        ----------
        annual_return : float, optional
            Assumed annual growth rate for the exponential domain model.
            Defaults to 1.07 (7 %).
        """
        self._annual_return = annual_return or self.DEFAULT_ANNUAL_RETURN
        self._domain_params = None  # set after fit()
        self._gpr: GaussianProcessRegressor | None = None

    # ------------------------------------------------------------------
    # Data acquisition
    # ------------------------------------------------------------------

    def fetch_data(
        self, ticker: str, start: str
    ) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        """Download historical closing prices via Yahoo Finance.

        Parameters
        ----------
        ticker : str
            Yahoo Finance ticker symbol, e.g. ``"AAPL"`` or ``"BTC-USD"``.
        start : str
            Start date string in ``YYYY-MM-DD`` format.

        Returns
        -------
        time : np.ndarray
            Integer time index (0, 1, 2, …) representing trading days.
        prices : np.ndarray
            Closing prices corresponding to each trading day.
        dates : pd.DatetimeIndex
            Calendar dates for each trading day.
        """
        logger.info("Downloading %s from %s", ticker, start)
        raw = yf.download(ticker, start=start, progress=False, auto_adjust=True)

        if raw.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol and date range.")

        # Handle both single-ticker and multi-ticker DataFrames
        if "Close" in raw.columns:
            prices = raw["Close"].to_numpy().flatten()
        elif isinstance(raw.columns, pd.MultiIndex):
            prices = raw.loc[:, "Close"].to_numpy().flatten()
        else:
            raise KeyError("Could not locate 'Close' column in downloaded data.")

        prices = prices.astype(float)
        time = np.arange(len(prices), dtype=float)
        dates = raw.index

        logger.info("Fetched %d trading days (%s → %s)", len(prices), dates[0].date(), dates[-1].date())
        return time, prices, dates

    # ------------------------------------------------------------------
    # Train / test split
    # ------------------------------------------------------------------

    def split_data(
        self,
        time: np.ndarray,
        prices: np.ndarray,
        split_factor: float = 0.7,
        backtest: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split time-series into training and evaluation sets.

        Parameters
        ----------
        time : np.ndarray
            Integer time index from :meth:`fetch_data`.
        prices : np.ndarray
            Closing prices from :meth:`fetch_data`.
        split_factor : float
            Fraction of data used for training (0 < split_factor < 1).
        backtest : bool
            If ``True``, test set is taken from historical data for evaluation.
            If ``False``, test set is extrapolated into the *future*.

        Returns
        -------
        t_train, p_train, t_test, p_test : np.ndarray
            Time and price arrays for train and test splits.
        """
        if not 0 < split_factor < 1:
            raise ValueError("split_factor must be between 0 and 1 (exclusive).")

        if backtest:
            cut = int(round(split_factor * len(time)))
            t_train, p_train = time[:cut], prices[:cut]
            t_test, p_test = time[cut + 1:], prices[cut + 1:]
        else:
            # Real-world forecast: train on all data, project into the future
            dt = time[1] - time[0]
            span = time.max() - time.min()
            t_train, p_train = time.copy(), prices.copy()
            t_test = np.arange(time.max(), time.max() + (1 - split_factor) * span, dt)
            p_test = np.array([])

        return t_train, p_train, t_test, p_test

    # ------------------------------------------------------------------
    # Domain model (exponential growth)
    # ------------------------------------------------------------------

    def _domain_model(self, x: np.ndarray, a: float, c: float) -> np.ndarray:
        """Exponential domain model: ``y = a * exp(b * x) + c``.

        ``b`` is fixed to the assumed annual return rate so that domain
        knowledge constrains the long-term trajectory.
        """
        return a * np.exp(self._annual_return * x) + c

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        time_scaled: np.ndarray,
        prices: np.ndarray,
        length_scale: float = 0.7,
        n_restarts: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit the domain + GP model to training data.

        Parameters
        ----------
        time_scaled : np.ndarray, shape (n, 1)
            Normalised (MinMax-scaled) time index.
        prices : np.ndarray, shape (n,)
            Training prices.
        length_scale : float
            RBF kernel length scale for the Gaussian Process.
        n_restarts : int
            Number of optimizer restarts for GP hyperparameter fitting.

        Returns
        -------
        forecast : np.ndarray   — combined model fit on training data
        sigma     : np.ndarray  — 1-σ uncertainty from the GP
        domain_fit: np.ndarray  — exponential domain-model fit only
        """
        # 1. Fit exponential domain model
        self._domain_params, _ = curve_fit(self._domain_model, time_scaled[:, 0], prices)
        domain_fit = self._domain_model(time_scaled[:, 0], *self._domain_params)

        # 2. Compute residuals and fit GP on them
        residuals = prices - domain_fit
        sigma_est = np.std(residuals) * 15  # conservative safety margin

        kernel = (
            1.0 * RBF(length_scale=length_scale, length_scale_bounds=(length_scale * 0.1, length_scale * 10))
            + 1e3 * WhiteKernel(
                noise_level=1e2 * sigma_est,
                noise_level_bounds=(1e1 * sigma_est, 1e2 * sigma_est),
            )
        )
        self._gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=n_restarts, alpha=0.5)
        self._gpr.fit(time_scaled, residuals)

        # 3. Combine
        gp_fit, sigma = self._gpr.predict(time_scaled, return_std=True)
        forecast = gp_fit + domain_fit

        logger.info("Model fitted on %d training samples.", len(prices))
        return forecast, sigma, domain_fit

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self, time_scaled: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate predictions for new (unseen) time steps.

        Parameters
        ----------
        time_scaled : np.ndarray, shape (n, 1)
            Normalised time index for the prediction horizon.

        Returns
        -------
        forecast : np.ndarray  — predicted price
        sigma    : np.ndarray  — 1-σ uncertainty
        domain   : np.ndarray  — domain model component only
        """
        if self._gpr is None or self._domain_params is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")

        domain = self._domain_model(time_scaled[:, 0], *self._domain_params)
        gp_pred, sigma = self._gpr.predict(time_scaled, return_std=True)
        forecast = gp_pred + domain

        return forecast, sigma, domain

    # ------------------------------------------------------------------
    # Visualisation (matplotlib — used by scripts)
    # ------------------------------------------------------------------

    def plot_results(
        self,
        t_train: np.ndarray,
        forecast: np.ndarray,
        sigma: np.ndarray,
        t_test: np.ndarray,
        forecast_future: np.ndarray,
        sigma_future: np.ndarray,
        time: np.ndarray,
        prices: np.ndarray,
        ticker: str,
    ) -> None:
        """Plot training fit and test-set forecast with confidence bands."""
        plt.style.use("seaborn-v0_8")

        plt.plot(t_train, forecast, "b-", linewidth=2, label="Model Fit (Train)")
        plt.fill_between(
            t_train,
            forecast - 3 * sigma,
            forecast + 3 * sigma,
            alpha=0.2,
            color="blue",
            label="99 % CI (Train)",
        )

        plt.plot(t_test, forecast_future, "k-.", linewidth=2, label="Forecast (Test)")
        plt.fill_between(
            t_test,
            forecast_future - 3 * sigma_future,
            forecast_future + 3 * sigma_future,
            alpha=0.15,
            color="green",
            label="99 % CI (Test)",
        )
        plt.fill_between(
            t_test,
            forecast_future - sigma_future,
            forecast_future + sigma_future,
            alpha=0.4,
            color="green",
            label="68 % CI (Test)",
        )

        plt.scatter(time, prices, label=ticker, c="coral", s=4, zorder=5)
        plt.xlabel("Trading Day", fontsize=13)
        plt.ylabel("Closing Price (USD)", fontsize=13)
        plt.legend(loc="upper left", fontsize=9)
