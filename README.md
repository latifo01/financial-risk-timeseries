# Financial Risk and Time-Series Lab

An end-to-end research pipeline for daily equity returns and quarterly macro
series. It combines stationarity diagnostics, GARCH-family volatility models,
HAR-RV features, chronological evaluation and VaR/ES backtesting.

> Research and portfolio use only. VaR is a model estimate, not a loss bound or
> investment recommendation.

## Audit correction: remove look-ahead from the backtest

The previous implementation fitted a volatility model on the full return series
and reused its conditional volatility inside the test period. That setup cannot
support an out-of-sample claim.

The validated coverage test now uses a rolling historical forecast. For forecast
origin `t` and window `w`:

```text
information(t) = returns[t-w : t]
forecast(t)    = quantile and tail mean estimated from information(t)
realization(t) = returns[t]
```

The realized return at `t`, and every later value, is unavailable to the
forecast. A regression test mutates all future values and verifies that the
first forecast is unchanged. GARCH models remain useful descriptive experiments,
but are not presented as out-of-sample VaR evidence unless recursively refitted.

## Engineering decisions

| Decision | Alternative rejected | Reason and trade-off |
| --- | --- | --- |
| Rolling historical VaR for the validated backtest | Reuse full-sample GARCH volatility | Makes the information set auditable; adapts more slowly to regime changes. |
| Lag every rolling feature | Use same-day realized statistics | Prevents feature leakage at the cost of losing the first window of observations. |
| Chronological train/test boundaries | Randomly shuffle returns | Preserves temporal order; estimates can be more sensitive to the chosen period. |
| Preserve GARCH as a separate experiment | Delete it or overclaim it | Shows volatility modelling while keeping the evidence boundary explicit. |
| Record market-data provenance and SHA-256 | Commit an undocumented CSV | Makes the snapshot identifiable; provider corrections can still alter later downloads. |
| Finite Kupiec edge-case arithmetic | Let zero/all violations produce infinities | Keeps tests stable, but a valid likelihood calculation still does not prove model adequacy. |

## Data flow

```mermaid
flowchart LR
  A["Prices + provenance"] --> B["Validate and compute log returns"]
  B --> C["Lagged features"]
  C --> D["Chronological split"]
  D --> E["Volatility experiments"]
  D --> F["Rolling historical VaR/ES"]
  F --> G["Violations + Kupiec coverage"]
  E --> H["Forecast API after fitting"]
```

## Reproduce the analysis

Expected inputs:

```text
data/01_raw/loreal.csv   # columns: Dates, LOREAL
data/01_raw/macro.csv    # columns: time, PIB, optional predictors
```

Use deterministic synthetic inputs for a smoke test:

```bash
python scripts/generate_demo_data.py
kedro run
pytest -q
```

Or create a timestamped market snapshot:

```bash
python scripts/download_market_data.py --ticker OR.PA --start 2000-01-01
```

The downloader writes ticker, date range, provider, UTC download time and file
SHA-256 to `data/01_raw/market_provenance.json`. Macro data must be supplied
separately with its provider and license. Synthetic data is test input, not
empirical market evidence.

For the lightweight risk backtest only:

```bash
python run_financial_risk.py --confidence 0.99 --window 252
```

## API contract

After fitting the models:

```bash
uvicorn financial_risk.api.main:app --host 127.0.0.1 --port 8001
```

`POST /risk` returns one-day and horizon VaR/ES. Multi-day risk uses the square
root of the sum of forecast conditional variances; it does not multiply an
already h-step volatility by `sqrt(h)`. The response states the assumptions of
zero return autocorrelation and a stable residual quantile. Horizon forecasts
therefore require a separate horizon-matched backtest.

## How to review the repository

| Question | File |
| --- | --- |
| How are prices validated and returns/features built? | `src/financial_risk/pipelines/preprocessing/nodes.py` |
| Which volatility models are fitted? | `src/financial_risk/pipelines/volatility_models/nodes.py` |
| How are VaR, ES and Kupiec statistics computed? | `src/financial_risk/pipelines/evaluation/nodes.py` |
| What proves the first forecast ignores the future? | `tests/test_risk_backtest.py` |
| How is the service contract exposed? | `src/financial_risk/api/main.py` |
| Where are Kedro inputs and parameters declared? | `conf/base/catalog.yml`, `conf/base/parameters.yml` |

```text
src/financial_risk/pipelines/  Kedro preprocessing, modelling and evaluation
src/financial_risk/api/        FastAPI inference surface
scripts/                       Demo generation and market download
tests/                         No-look-ahead and risk-metric contracts
conf/base/                     Versioned catalog and parameters
run_financial_risk.py          Lightweight rolling backtest entry point
```

## Evidence boundary and limitations

- Positive, finite, time-ordered prices are enforced before log returns.
- Rolling features are lagged and splits are chronological.
- Kupiec edge cases use finite log-likelihood arithmetic.
- A Kupiec non-rejection is not proof of correctness: power, exception
  independence and tail severity still matter.
- Historical VaR reacts slowly to regime changes; GARCH estimates depend on
  specification, innovation distribution and parameter stability.
- Corporate actions, survivorship choices and provider corrections must be
  represented in provenance before quoting empirical results.
- The demo dataset and tests validate software behavior, not investment performance.

## License

MIT. See [`LICENSE`](LICENSE).
