"""Standalone no-look-ahead VaR smoke test."""

import argparse
from pathlib import Path

import pandas as pd

from financial_risk.pipelines.evaluation.nodes import kupiec_pof_test, rolling_historical_var_forecasts
from financial_risk.pipelines.preprocessing.nodes import compute_log_returns, load_loreal_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/01_raw/loreal.csv"))
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--window", type=int, default=252)
    args = parser.parse_args()
    raw = pd.read_csv(args.input)
    prices = load_loreal_data(raw, "Dates", "LOREAL")
    returns = compute_log_returns(prices)
    start = max(args.window, int(len(returns) * .8))
    forecasts = rolling_historical_var_forecasts(
        returns["log_return"], args.confidence, args.window, start
    )
    summary = kupiec_pof_test(
        returns, confidence_level=args.confidence, train_ratio=.8,
        backtest_window=args.window,
    )
    output = Path("data/07_reporting")
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(output / "rolling_var_forecasts.csv")
    summary.to_csv(output / "kupiec_results.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
