"""Financial Risk — Volatility Models Nodes.

Fits GARCH(1,1), GJR-GARCH(1,1,1), and EGARCH(1,1) models
using the `arch` library. Selects best model by AIC/BIC.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model  # type: ignore

logger = logging.getLogger(__name__)


def _fit_single_garch(
    returns: pd.Series,
    model_type: str,
    distribution: str,
    mean_lags: int,
) -> tuple[Any, dict[str, float]]:
    """Fit a single GARCH-family model and return fit + metrics.

    Args:
        returns: Log-return series (percentage scale works better with arch).
        model_type: 'GARCH', 'GJR-GARCH', or 'EGARCH'.
        distribution: 'normal', 't', or 'skewt'.
        mean_lags: Number of AR lags in mean model.

    Returns:
        Tuple of (fitted model result, metrics dict).
    """
    vol_map = {"GARCH": "Garch", "GJR-GARCH": "EGARCH" if False else "GJR", "EGARCH": "EGARCH"}
    vol_kwarg = {"GARCH": {"vol": "Garch", "p": 1, "q": 1},
                 "GJR-GARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
                 "EGARCH": {"vol": "EGARCH", "p": 1, "q": 1}}

    spec = vol_kwarg.get(model_type, {"vol": "Garch", "p": 1, "q": 1})
    am = arch_model(
        returns * 100,  # scale to % for numerical stability
        mean="ARX",
        lags=mean_lags,
        dist=distribution,
        **spec,
    )
    result = am.fit(disp="off", show_warning=False)
    params = result.params

    metrics = {
        "model": model_type,
        "distribution": distribution,
        "aic": round(result.aic, 4),
        "bic": round(result.bic, 4),
        "log_likelihood": round(result.loglikelihood, 4),
        "persistence": round(
            float(params.get("alpha[1]", 0)) + float(params.get("beta[1]", 0)),
            4
        ),
    }

    # GJR-GARCH asymmetry: gamma parameter
    if "gamma[1]" in params:
        metrics["gamma_asymmetry"] = round(float(params["gamma[1]"]), 4)

    logger.info(
        "%s(%s): AIC=%.4f | BIC=%.4f | Persistence=%.4f",
        model_type, distribution, metrics["aic"], metrics["bic"], metrics["persistence"],
    )
    return result, metrics


def fit_volatility_models(
    log_returns: pd.DataFrame,
    p: int = 1,
    q: int = 1,
    distribution: str = "t",
    mean_lags: int = 1,
    models_to_fit: list[str] = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fit GARCH, GJR-GARCH, and EGARCH models. Return best model + all fits.

    The GJR-GARCH is expected to perform best given the sign-bias detected
    in the original analysis (negative shocks amplify volatility more than positive).

    Args:
        log_returns: DataFrame with 'log_return' column.
        p: GARCH order p.
        q: GARCH order q.
        distribution: Innovation distribution ('t', 'normal', 'skewt').
        mean_lags: AR lags in mean equation.
        models_to_fit: List of model types to fit.

    Returns:
        Tuple of (comparison DataFrame, GARCH result, GJR-GARCH result, EGARCH result).
    """
    if models_to_fit is None:
        models_to_fit = ["GARCH", "GJR-GARCH", "EGARCH"]

    returns = log_returns["log_return"].dropna()
    results = {}
    metrics_list = []

    for model_type in models_to_fit:
        fit, metrics = _fit_single_garch(returns, model_type, distribution, mean_lags)
        results[model_type] = fit
        metrics_list.append(metrics)

    comparison = pd.DataFrame(metrics_list).sort_values("bic")
    best_name = comparison.iloc[0]["model"]
    logger.info("Best volatility model by BIC: %s", best_name)

    # Return all three (or None placeholders)
    garch_result = results.get("GARCH")
    gjr_result = results.get("GJR-GARCH")
    egarch_result = results.get("EGARCH")

    return comparison, garch_result, gjr_result, egarch_result


def compute_conditional_volatility(
    log_returns: pd.DataFrame,
    garch_model: Any,
    gjr_garch_model: Any,
) -> pd.DataFrame:
    """Extract conditional volatility series from GARCH and GJR-GARCH models.

    Args:
        log_returns: Original log-return DataFrame.
        garch_model: Fitted GARCH model result.
        gjr_garch_model: Fitted GJR-GARCH model result.

    Returns:
        DataFrame with date index and conditional_vol_garch, conditional_vol_gjr columns.
    """
    returns = log_returns["log_return"].dropna()
    df = pd.DataFrame(index=returns.index)

    if garch_model is not None:
        df["conditional_vol_garch"] = garch_model.conditional_volatility / 100  # back to raw scale
    if gjr_garch_model is not None:
        df["conditional_vol_gjr"] = gjr_garch_model.conditional_volatility / 100

    df["realized_vol_21d"] = returns.rolling(21).std()
    df = df.dropna()

    logger.info(
        "Conditional volatility computed: mean_GARCH=%.4f | mean_GJR=%.4f",
        df.get("conditional_vol_garch", pd.Series([float("nan")])).mean(),
        df.get("conditional_vol_gjr", pd.Series([float("nan")])).mean(),
    )
    return df
