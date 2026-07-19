import numpy as np
import pandas as pd
import pytest

from financial_risk.pipelines.evaluation.nodes import (
    kupiec_likelihood_ratio,
    rolling_historical_var_forecasts,
)
from financial_risk.pipelines.preprocessing.nodes import compute_log_returns


def test_log_returns_are_exact_and_prices_must_be_positive():
    frame = pd.DataFrame({"price": [100.0, 110.0, 121.0]}, index=pd.date_range("2024-01-01", periods=3))
    result = compute_log_returns(frame)
    np.testing.assert_allclose(result["log_return"], [np.log(1.1), np.log(1.1)])
    with pytest.raises(ValueError, match="positive"):
        compute_log_returns(pd.DataFrame({"price": [1.0, 0.0]}))


def test_forecast_at_t_never_uses_t_or_future_values():
    index = pd.date_range("2020-01-01", periods=80)
    base = pd.Series(np.linspace(-0.03, 0.03, 80), index=index)
    original = rolling_historical_var_forecasts(base, window=30, start_index=50)
    changed = base.copy()
    changed.iloc[50:] = -99.0
    mutated = rolling_historical_var_forecasts(changed, window=30, start_index=50)
    assert original.iloc[0]["var_forecast"] == mutated.iloc[0]["var_forecast"]
    assert original.iloc[0]["history_end"] == index[49]


@pytest.mark.parametrize("violations", [0, 10])
def test_kupiec_edges_are_finite(violations):
    statistic, p_value = kupiec_likelihood_ratio(violations, 10, 0.05)
    assert np.isfinite(statistic)
    assert 0 <= p_value <= 1
