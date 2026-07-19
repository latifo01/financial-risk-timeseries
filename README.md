# Financial Risk & Time-Series Lab

An end-to-end research pipeline for daily equity returns and quarterly macro
series. It combines stationarity diagnostics, GARCH-family volatility models,
HAR-RV features, chronological forecast evaluation and VaR/ES backtesting.

> Research and portfolio use only. VaR is a model estimate, not a loss bound or
> investment recommendation.

## The main audit fix: no look-ahead VaR

The previous implementation fitted a volatility model on the full return series
and reused its conditional volatility inside the test period. That cannot support
an out-of-sample claim.

The validated coverage test now uses a transparent rolling historical forecast:
for day `t`, VaR and ES use only observations `[t-window, ..., t-1]`. The realized
return at `t` and every future return are unavailable. A unit test mutates all
future values and proves that the first forecast is unchanged. The fitted GARCH
models remain useful descriptive/forecasting experiments, but they are not passed
off as an out-of-sample VaR backtest unless they are refitted recursively.

## Reproducible paths

```text
data/01_raw/loreal.csv   # columns Dates, LOREAL
data/01_raw/macro.csv    # time, PIB and optional macro predictors
```

Use either a deterministic synthetic smoke test:

```bash
python scripts/generate_demo_data.py
kedro run
pytest -q
```

or download a timestamped market snapshot:

```bash
python scripts/download_market_data.py --ticker OR.PA --start 2000-01-01
```

The downloader writes a SHA-256, ticker, date range, provider and UTC download
time to `data/01_raw/market_provenance.json`. Supply macro data separately and
document its provider/license. Do not interpret the synthetic generator as real
market evidence.

For the lightweight risk backtest only:

```bash
python run_financial_risk.py --confidence 0.99 --window 252
```

## API

After fitting the models:

```bash
uvicorn financial_risk.api.main:app --host 127.0.0.1 --port 8001
```

`POST /risk` returns one-day and horizon VaR/ES. Multi-day risk uses the square
root of the sum of forecast conditional variances; it does not multiply an
already h-step volatility by `sqrt(h)`. The response warns that this aggregation
assumes zero return autocorrelation and a stable residual quantile, and therefore
requires its own horizon backtest.

## Evidence and limitations

- Positive, finite, time-ordered prices are enforced before log returns.
- Rolling features are lagged; train/test splits are chronological.
- Kupiec edge cases (zero or all violations) use finite log-likelihood arithmetic.
- A non-rejection in a Kupiec test is not proof that a model is correct; test
  power, independence of exceptions and tail severity still matter.
- Historical VaR reacts slowly to regime changes, while GARCH estimates depend
  on specification, innovation distribution and parameter stability.
- Provider corrections, corporate actions and survivorship choices must be
  captured in provenance before quoting empirical results.
