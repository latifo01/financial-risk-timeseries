"""Financial Risk — Data Ingestion + Preprocessing Nodes.

Handles: CSV loading, log-return computation, stationarity testing,
Kalman filter imputation for macroeconomic series.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

logger = logging.getLogger(__name__)


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_loreal_data(loreal_raw: pd.DataFrame, date_col: str, price_col: str) -> pd.DataFrame:
    """Parse and clean L'Oréal stock price data.

    Args:
        loreal_raw: Raw CSV as DataFrame.
        date_col: Name of the date column.
        price_col: Name of the price column.

    Returns:
        DataFrame with DatetimeIndex and 'price' column.
    """
    df = loreal_raw.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.rename(columns={price_col: "price"})
    df = df[["price"]].dropna()
    logger.info("L'Oréal data: %d observations (%s → %s)",
                len(df), df.index[0].date(), df.index[-1].date())
    return df


def load_macro_data(macro_raw: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Parse and clean macroeconomic quarterly data.

    Args:
        macro_raw: Raw CSV as DataFrame.
        date_col: Name of the date column.

    Returns:
        DataFrame with DatetimeIndex and quarterly frequency.
    """
    df = macro_raw.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    logger.info("Macro data: %d observations | %d variables | %.1f%% missing",
                len(df), df.shape[1], 100 * df.isna().mean().mean())
    return df


# ─── Log Returns ─────────────────────────────────────────────────────────────

def compute_log_returns(loreal_data: pd.DataFrame) -> pd.DataFrame:
    """Compute log-returns and annualized realized volatility proxy.

    Args:
        loreal_data: DataFrame with 'price' column.

    Returns:
        DataFrame with: log_return, price, rolling_vol_21d, rolling_vol_63d.
    """
    if "price" not in loreal_data.columns:
        raise ValueError("loreal_data must contain a 'price' column")
    df = loreal_data.copy().sort_index()
    if df.index.has_duplicates:
        raise ValueError("price index must not contain duplicate timestamps")
    df["price"] = pd.to_numeric(df["price"], errors="raise")
    if not np.isfinite(df["price"]).all() or (df["price"] <= 0).any():
        raise ValueError("prices must be finite and strictly positive")
    df["log_return"] = np.log(df["price"]).diff()
    df = df.dropna()

    # Realized volatility proxies (rolling std of log-returns)
    df["realized_vol_21d"] = df["log_return"].rolling(21).std() * np.sqrt(252)
    df["realized_vol_63d"] = df["log_return"].rolling(63).std() * np.sqrt(252)

    mu = df["log_return"].mean()
    sigma = df["log_return"].std()
    skew = df["log_return"].skew()
    kurt = df["log_return"].kurtosis()

    logger.info("Log-return stats: μ=%.6f | σ=%.4f | σ_ann=%.2f%% | skew=%.4f | kurt_excess=%.4f",
                mu, sigma, sigma * np.sqrt(252) * 100, skew, kurt)
    logger.info("Min return: %.2f%% | Max return: %.2f%%",
                df["log_return"].min() * 100, df["log_return"].max() * 100)
    return df


# ─── Stationarity Testing ────────────────────────────────────────────────────

def test_stationarity(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Run ADF and KPSS tests on price level and log-returns.

    Args:
        log_returns: DataFrame with 'price' and 'log_return' columns.

    Returns:
        Stationarity report DataFrame.
    """

    def _adf(series: pd.Series, name: str) -> dict[str, Any]:
        result = adfuller(series.dropna(), autolag="AIC")
        return {
            "series": name, "test": "ADF",
            "statistic": round(result[0], 4),
            "p_value": round(result[1], 4),
            "lags": result[2],
            "is_stationary": result[1] < 0.05,
        }

    def _kpss(series: pd.Series, name: str) -> dict[str, Any]:
        result = kpss(series.dropna(), regression="c", nlags="auto")
        return {
            "series": name, "test": "KPSS",
            "statistic": round(result[0], 4),
            "p_value": round(result[1], 4),
            "lags": result[2],
            "is_stationary": result[1] > 0.05,  # KPSS: H0=stationary, reject if p < 0.05
        }

    records = []
    for test_fn in [_adf, _kpss]:
        records.append(test_fn(log_returns["price"], "price_level"))
        records.append(test_fn(log_returns["log_return"], "log_return"))

    report = pd.DataFrame(records)
    logger.info("Stationarity report:\n%s", report.to_string(index=False))
    return report


# ─── Macro Imputation ────────────────────────────────────────────────────────

def impute_macro(macro_data: pd.DataFrame, method: str = "kalman") -> pd.DataFrame:
    """Impute missing values in macro series using Kalman filter or linear interpolation.

    Args:
        macro_data: Raw quarterly macro DataFrame.
        method: 'kalman' or 'linear'.

    Returns:
        Imputed DataFrame (same shape).
    """
    df = macro_data.copy()
    missing_by_col = df.isna().sum()
    logger.info("Missing values before imputation:\n%s",
                missing_by_col[missing_by_col > 0].to_string())

    if method == "kalman":
        try:
            from pykalman import KalmanFilter  # type: ignore
            for col in df.columns:
                if df[col].isna().any():
                    vals = df[col].values.reshape(-1, 1).astype(float)
                    kf = KalmanFilter(n_dim_obs=1, n_dim_state=1)
                    kf = kf.em(vals, n_iter=10)
                    smoothed, _ = kf.smooth(vals)
                    df[col] = smoothed.flatten()
        except ImportError:
            logger.warning("pykalman not available, falling back to linear interpolation")
            method = "linear"

    if method == "linear":
        df = df.interpolate(method="linear", axis=0).ffill().bfill()

    logger.info("Imputation complete (%s). Remaining NaN: %d", method, df.isna().sum().sum())
    return df


# ─── HAR Features ────────────────────────────────────────────────────────────

def compute_har_features(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Compute HAR-RV (Heterogeneous Autoregressive) features.

    The HAR model (Corsi 2009) decomposes realized volatility into:
    - Daily: RV_t-1
    - Weekly: mean(RV_t-5:t-1)
    - Monthly: mean(RV_t-22:t-1)

    These lag structures capture short, medium, and long memory in volatility.

    Args:
        log_returns: DataFrame with 'log_return' and 'realized_vol_21d'.

    Returns:
        DataFrame ready for HAR-RV regression.
    """
    df = log_returns[["log_return", "realized_vol_21d"]].copy()

    # Compute squared returns as a simple realized volatility proxy
    df["rv"] = df["log_return"] ** 2

    df["rv_daily"] = df["rv"].shift(1)
    df["rv_weekly"] = df["rv"].rolling(5).mean().shift(1)
    df["rv_monthly"] = df["rv"].rolling(22).mean().shift(1)

    # Target: next-day realized variance
    df["rv_target"] = df["rv"]

    df = df.dropna()
    logger.info("HAR features: %d observations | Features: rv_daily, rv_weekly, rv_monthly", len(df))
    return df


def build_macro_lags(
    macro_clean: pd.DataFrame,
    target_col: str = "PIB",
    lag_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build lagged macro features for GDP forecasting (ARIMAX/BVAR inputs).

    Based on Granger causality results: ConstrProd → PIB (p=0.0003),
    ServiceCA, IndusCA are also significant predictors.

    Args:
        macro_clean: Imputed macro DataFrame.
        target_col: Name of the GDP column.
        lag_cols: Columns to include as lagged regressors.

    Returns:
        Differenced, stationary macro feature matrix.
    """
    if lag_cols is None:
        lag_cols = ["ConstrProd", "ServiceCA", "IndusCA", "EUR_USD", "Interet"]

    available = [c for c in lag_cols if c in macro_clean.columns]
    logger.info("Building macro lags for: %s", available)

    df = macro_clean[[target_col] + available].copy()

    # First difference to achieve stationarity (all are I(1))
    df_diff = df.diff().dropna()
    df_diff.columns = [f"d_{c}" for c in df.columns]

    # Add 1-quarter and 4-quarter lags of ConstrProd (leading indicator)
    if "ConstrProd" in available:
        df_diff["d_ConstrProd_lag1"] = df_diff["d_ConstrProd"].shift(1)
        df_diff["d_ConstrProd_lag4"] = df_diff["d_ConstrProd"].shift(4)

    df_diff = df_diff.dropna()
    logger.info("Macro lag features: %s observations | %d features", len(df_diff), df_diff.shape[1])
    return df_diff
