"""Financial Risk — Evaluation Nodes: VaR, ES, Kupiec Test, DM Test.

Implements the full risk backtesting suite:
- Value at Risk (VaR) via filtered historical simulation
- Expected Shortfall (Conditional VaR)
- Kupiec POF (Proportion of Failures) test
- Christoffersen independence test
- Diebold-Mariano forecast accuracy test
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def compute_var_es(
    log_returns: pd.DataFrame,
    garch_model: Any,
    gjr_garch_model: Any,
    var_confidence_levels: list[float] = None,
    backtest_window: int = 252,
) -> pd.DataFrame:
    """Compute VaR and ES using filtered historical simulation (GARCH-filtered returns).

    Filtered Historical Simulation:
    1. Standardize returns by GARCH conditional volatility: z_t = r_t / sigma_t
    2. Historical distribution of z_t is the empirical distribution
    3. VaR_t = quantile(z_t hist) × sigma_t+1_forecast
    4. ES_t = mean(z_t below VaR quantile) × sigma_t+1_forecast

    Args:
        log_returns: DataFrame with 'log_return'.
        garch_model: Fitted GARCH result.
        gjr_garch_model: Fitted GJR-GARCH result.
        var_confidence_levels: List of confidence levels, e.g. [0.95, 0.99].
        backtest_window: Rolling window for backtest.

    Returns:
        DataFrame with VaR and ES columns per confidence level per model.
    """
    if var_confidence_levels is None:
        var_confidence_levels = [0.95, 0.99]

    returns = log_returns["log_return"].dropna()
    records = []

    for model_name, model_result in [("GARCH", garch_model), ("GJR-GARCH", gjr_garch_model)]:
        if model_result is None:
            continue
        cond_vol = model_result.conditional_volatility / 100  # back to raw scale
        cond_vol = pd.Series(cond_vol, index=returns.index[-len(cond_vol):])

        # Align
        common_idx = returns.index.intersection(cond_vol.index)
        r_aligned = returns.loc[common_idx]
        v_aligned = cond_vol.loc[common_idx]
        std_resid = r_aligned / v_aligned  # standardized residuals

        for cl in var_confidence_levels:
            alpha = 1 - cl  # e.g. 0.05 for 95% VaR

            # Forecast 1-step-ahead conditional volatility
            forecast = model_result.forecast(horizon=1, reindex=False)
            sigma_next = float(np.sqrt(forecast.variance.iloc[-1, 0])) / 100

            # Historical quantile of standardized residuals
            var_quantile = np.percentile(std_resid, 100 * alpha)
            var_value = var_quantile * sigma_next  # 1-day VaR (negative)
            es_value = std_resid[std_resid <= var_quantile].mean() * sigma_next

            records.append({
                "model": model_name,
                "confidence_level": cl,
                "var_1day": round(var_value, 6),
                "es_1day": round(es_value, 6),
                "sigma_next_day": round(sigma_next, 6),
                "var_annualized_pct": round(var_value * np.sqrt(252) * 100, 4),
            })
            logger.info(
                "%s VaR(%.0f%%): %.4f%% | ES: %.4f%%",
                model_name, 100 * cl, var_value * 100, es_value * 100,
            )

    return pd.DataFrame(records)


def _legacy_kupiec_pof_test(
    log_returns: pd.DataFrame,
    garch_model: Any,
    confidence_level: float = 0.95,
    train_ratio: float = 0.8,
) -> pd.DataFrame:
    """Kupiec Proportion of Failures (POF) backtest for VaR.

    H0: The observed violation rate equals the expected rate (1 - CL).
    Test statistic: LR = -2 * log(L0 / L1) ~ chi-squared(1).

    Args:
        log_returns: Full log-return series.
        garch_model: Fitted GJR-GARCH model (preferred).
        confidence_level: VaR confidence level.
        train_ratio: Train/test split.

    Returns:
        DataFrame with Kupiec test results.
    """
    returns = log_returns["log_return"].dropna()
    n = len(returns)
    n_train = int(n * train_ratio)
    test_returns = returns.iloc[n_train:]

    alpha = 1 - confidence_level
    T = len(test_returns)

    if garch_model is None:
        # Fallback: unconditional normal VaR
        mu, sigma = returns.iloc[:n_train].mean(), returns.iloc[:n_train].std()
        var_forecast = stats.norm.ppf(alpha, loc=mu, scale=sigma)
        violations = (test_returns < var_forecast).sum()
    else:
        cond_vol = garch_model.conditional_volatility / 100
        cond_vol = cond_vol[-len(test_returns):]
        std_resid = returns.iloc[:n_train] / (garch_model.conditional_volatility[:n_train] / 100)
        var_quantile = np.percentile(std_resid.dropna(), 100 * alpha)
        var_forecasts = pd.Series(var_quantile * cond_vol, index=test_returns.index)
        violations = (test_returns < var_forecasts).values.sum()

    observed_rate = violations / T
    expected_rate = alpha

    # Kupiec LR statistic
    if violations == 0 or violations == T:
        lr_stat = float("inf")
        p_value = 0.0
    else:
        lr_stat = -2 * (
            np.log(expected_rate ** violations * (1 - expected_rate) ** (T - violations))
            - np.log(observed_rate ** violations * (1 - observed_rate) ** (T - violations))
        )
        p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    result = pd.DataFrame([{
        "confidence_level": confidence_level,
        "n_test_obs": T,
        "n_violations": int(violations),
        "observed_violation_rate": round(observed_rate, 4),
        "expected_violation_rate": round(expected_rate, 4),
        "kupiec_lr_stat": round(lr_stat, 4),
        "kupiec_p_value": round(p_value, 4),
        "var_model_valid": p_value > 0.05,
    }])

    logger.info(
        "Kupiec test (VaR %.0f%%): violations=%d/%d (%.1f%% vs expected %.1f%%) | p=%.4f | valid=%s",
        100 * confidence_level, violations, T,
        100 * observed_rate, 100 * expected_rate, p_value, p_value > 0.05,
    )
    return result


def rolling_historical_var_forecasts(
    returns: pd.Series,
    confidence_level: float = 0.95,
    window: int = 252,
    start_index: int | None = None,
) -> pd.DataFrame:
    """Generate strictly one-step-ahead historical VaR/ES forecasts.

    The forecast for position ``t`` only uses ``returns[t-window:t]``. The
    realized return at t and all future observations are unavailable by design.
    """
    clean = pd.Series(returns).dropna().astype(float)
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0.5, 1)")
    if window < 20 or len(clean) <= window:
        raise ValueError("returns must contain more observations than window (minimum 20)")
    alpha = 1 - confidence_level
    first = max(window, start_index or window)
    if first >= len(clean):
        raise ValueError("start_index leaves no out-of-sample observations")
    records = []
    for position in range(first, len(clean)):
        history = clean.iloc[position - window:position]
        value_at_risk = float(history.quantile(alpha))
        tail = history[history <= value_at_risk]
        expected_shortfall = float(tail.mean()) if not tail.empty else value_at_risk
        realized = float(clean.iloc[position])
        records.append({
            "date": clean.index[position], "realized_return": realized,
            "var_forecast": value_at_risk, "es_forecast": expected_shortfall,
            "violation": bool(realized < value_at_risk),
            "history_start": clean.index[position - window],
            "history_end": clean.index[position - 1],
        })
    return pd.DataFrame(records).set_index("date")


def kupiec_likelihood_ratio(violations: int, observations: int, alpha: float) -> tuple[float, float]:
    """Return a finite Kupiec LR and p-value, including 0/all violations."""
    from scipy.special import xlogy

    if observations < 1 or not 0 <= violations <= observations or not 0 < alpha < 1:
        raise ValueError("invalid Kupiec counts or alpha")
    observed = violations / observations
    log_null = xlogy(violations, alpha) + xlogy(observations - violations, 1 - alpha)
    log_alt = xlogy(violations, observed) + xlogy(observations - violations, 1 - observed)
    statistic = float(-2 * (log_null - log_alt))
    return statistic, float(stats.chi2.sf(statistic, df=1))


def kupiec_pof_test(
    log_returns: pd.DataFrame,
    garch_model: Any = None,
    confidence_level: float = 0.95,
    train_ratio: float = 0.8,
    backtest_window: int = 252,
) -> pd.DataFrame:
    """Backtest a no-look-ahead rolling historical VaR forecast.

    ``garch_model`` is retained for API compatibility but intentionally unused:
    a model fitted on the full series cannot support an out-of-sample claim.
    """
    del garch_model
    returns = log_returns["log_return"].dropna()
    start = max(backtest_window, int(len(returns) * train_ratio))
    forecasts = rolling_historical_var_forecasts(
        returns, confidence_level=confidence_level,
        window=backtest_window, start_index=start,
    )
    violations = int(forecasts["violation"].sum())
    observations = len(forecasts)
    alpha = 1 - confidence_level
    statistic, p_value = kupiec_likelihood_ratio(violations, observations, alpha)
    return pd.DataFrame([{
        "model": "rolling_historical_var",
        "confidence_level": confidence_level,
        "window": backtest_window,
        "n_test_obs": observations,
        "n_violations": violations,
        "observed_violation_rate": violations / observations,
        "expected_violation_rate": alpha,
        "kupiec_lr_stat": statistic,
        "kupiec_p_value": p_value,
        "coverage_not_rejected_5pct": bool(p_value > 0.05),
        "forecast_protocol": "each t uses only t-window through t-1",
    }])


def rolling_rmse_comparison(
    log_returns: pd.DataFrame,
    har_features: pd.DataFrame,
    train_ratio: float = 0.8,
) -> pd.DataFrame:
    """Compare ARIMA vs HAR-RV vs Naive benchmark via rolling RMSE on realized volatility.

    Args:
        log_returns: Log-return DataFrame with realized_vol_21d.
        har_features: HAR-RV feature DataFrame.
        train_ratio: Train/test split ratio.

    Returns:
        DataFrame with RMSE per model.
    """
    from statsmodels.tsa.arima.model import ARIMA

    rv = log_returns["realized_vol_21d"].dropna()
    n = len(rv)
    n_train = int(n * train_ratio)

    rv_train, rv_test = rv.iloc[:n_train], rv.iloc[n_train:]
    n_test = len(rv_test)

    # ── Naive: last known value ────────────────────────────────
    naive_preds = pd.Series([rv_train.iloc[-1]] * n_test, index=rv_test.index)
    rmse_naive = float(np.sqrt(((rv_test - naive_preds) ** 2).mean()))

    # ── ARIMA(1,1,0) on realized vol ─────────────────────────
    try:
        arima = ARIMA(rv_train.values, order=(1, 1, 0)).fit()
        arima_preds = arima.forecast(steps=n_test)
        rmse_arima = float(np.sqrt(((rv_test.values - arima_preds) ** 2).mean()))
    except Exception as e:
        logger.warning("ARIMA failed: %s", e)
        rmse_arima = float("nan")

    # ── HAR-RV OLS ────────────────────────────────────────────
    try:
        from statsmodels.regression.linear_model import OLS
        import statsmodels.api as sm

        har_feats = har_features[["rv_daily", "rv_weekly", "rv_monthly", "rv_target"]].dropna()
        n_har_train = int(len(har_feats) * train_ratio)
        x_train = sm.add_constant(har_feats.iloc[:n_har_train][["rv_daily", "rv_weekly", "rv_monthly"]])
        y_train = har_feats.iloc[:n_har_train]["rv_target"]
        x_test = sm.add_constant(har_feats.iloc[n_har_train:][["rv_daily", "rv_weekly", "rv_monthly"]])
        y_test = har_feats.iloc[n_har_train:]["rv_target"]

        har_model = OLS(y_train, x_train).fit()
        har_preds = har_model.predict(x_test)
        rmse_har = float(np.sqrt(((y_test.values - har_preds) ** 2).mean()))
    except Exception as e:
        logger.warning("HAR-RV failed: %s", e)
        rmse_har = float("nan")

    results = pd.DataFrame([
        {"model": "Naive (last value)", "rmse": round(rmse_naive, 6)},
        {"model": "ARIMA(1,1,0)", "rmse": round(rmse_arima, 6)},
        {"model": "HAR-RV", "rmse": round(rmse_har, 6)},
    ]).sort_values("rmse")

    logger.info("RMSE comparison (realized vol):\n%s", results.to_string(index=False))
    return results
