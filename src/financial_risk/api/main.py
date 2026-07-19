"""Local research API for conditional market-risk estimates."""
from __future__ import annotations

import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path("data/06_models")
_gjr_model = None
_garch_model = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _gjr_model, _garch_model
    for name, filename in [("_gjr_model", "gjr_garch_model.pkl"), ("_garch_model", "garch_model.pkl")]:
        path = MODEL_DIR / filename
        if path.exists():
            with path.open("rb") as stream:
                globals()[name] = pickle.load(stream)
    yield


app = FastAPI(
    title="Financial Risk Research API",
    description="Experimental VaR/ES estimates for model validation; not investment advice.",
    version="2.0.0",
    lifespan=lifespan,
)


class RiskRequest(BaseModel):
    confidence_level: float = Field(0.95, ge=0.90, le=0.999)
    horizon_days: int = Field(1, ge=1, le=10)


class RiskResponse(BaseModel):
    confidence_level: float
    horizon_days: int
    model_used: str
    var_1day: float
    var_horizon: float
    es_1day: float
    es_horizon: float
    conditional_volatility_1day_annualized: float
    persistence: float
    warning: str | None = None
    disclaimer: str = "Research estimate only; not investment advice."


@app.post("/risk", response_model=RiskResponse)
def compute_risk(request: RiskRequest) -> RiskResponse:
    model = _gjr_model or _garch_model
    if model is None:
        raise HTTPException(status_code=503, detail="Run the model pipeline before serving estimates.")
    name = "GJR-GARCH(1,1,1)-t" if _gjr_model is not None else "GARCH(1,1)-t"
    alpha = 1 - request.confidence_level
    forecast = model.forecast(horizon=request.horizon_days, reindex=False)
    future_variances = forecast.variance.iloc[-1].to_numpy(dtype=float)
    sigma_1day = float(np.sqrt(future_variances[0])) / 100
    # Approximate aggregate h-day risk by summing conditional one-day variances.
    sigma_horizon = float(np.sqrt(future_variances.sum())) / 100
    residuals = model.std_resid.dropna()
    quantile = float(np.percentile(residuals, 100 * alpha))
    tail_mean = float(residuals[residuals <= quantile].mean())
    params = model.params
    persistence = float(params.get("alpha[1]", 0)) + 0.5 * float(params.get("gamma[1]", 0)) + float(params.get("beta[1]", 0))
    warnings = []
    if persistence > .97:
        warnings.append(f"High estimated volatility persistence ({persistence:.4f}).")
    if request.horizon_days > 1:
        warnings.append(
            "Multi-day aggregation sums forecast variances and assumes zero return autocorrelation "
            "with a stable residual quantile; it needs a separate horizon backtest."
        )
    return RiskResponse(
        confidence_level=request.confidence_level, horizon_days=request.horizon_days,
        model_used=name, var_1day=quantile * sigma_1day,
        var_horizon=quantile * sigma_horizon, es_1day=tail_mean * sigma_1day,
        es_horizon=tail_mean * sigma_horizon,
        conditional_volatility_1day_annualized=sigma_1day * np.sqrt(252),
        persistence=persistence, warning=" ".join(warnings) or None,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": (_gjr_model or _garch_model) is not None}


if __name__ == "__main__":
    uvicorn.run("financial_risk.api.main:app", host="127.0.0.1", port=8001)
