"""Generate deterministic synthetic inputs that exercise the full Kedro graph."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    output = Path("data/01_raw")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-01", periods=900)
    returns = rng.normal(.0002, .012, len(dates))
    prices = 100 * np.exp(np.cumsum(returns))
    pd.DataFrame({"Dates": dates, "LOREAL": prices}).to_csv(output / "loreal.csv", index=False)

    quarters = pd.date_range("2000-01-01", periods=100, freq="QS")
    trend = np.arange(len(quarters), dtype=float)
    pd.DataFrame({
        "time": quarters, "PIB": 100 + .5 * trend + rng.normal(0, .5, len(trend)),
        "ConstrProd": 50 + .1 * trend + rng.normal(0, 1, len(trend)),
        "ServiceCA": 80 + .3 * trend + rng.normal(0, .8, len(trend)),
        "IndusCA": 60 + .2 * trend + rng.normal(0, .9, len(trend)),
        "EUR_USD": 1.1 + rng.normal(0, .03, len(trend)),
        "Interet": 2 + rng.normal(0, .2, len(trend)),
    }).to_csv(output / "macro.csv", index=False)
    print("Generated synthetic demo inputs in data/01_raw (not empirical evidence).")


if __name__ == "__main__":
    main()
