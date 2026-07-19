"""Financial Risk — Full Pipeline Registry."""
from kedro.pipeline import Pipeline, node, pipeline

from financial_risk.pipelines.preprocessing.nodes import (
    build_macro_lags,
    compute_har_features,
    compute_log_returns,
    impute_macro,
    load_loreal_data,
    load_macro_data,
    test_stationarity,
)
from financial_risk.pipelines.volatility_models.nodes import (
    compute_conditional_volatility,
    fit_volatility_models,
)
from financial_risk.pipelines.evaluation.nodes import (
    compute_var_es,
    kupiec_pof_test,
    rolling_rmse_comparison,
)


def _data_pipeline() -> Pipeline:
    return pipeline([
        node(load_loreal_data,
             inputs={"loreal_raw": "loreal_raw",
                     "date_col": "params:data.loreal_date_col",
                     "price_col": "params:data.loreal_price_col"},
             outputs="loreal_data", name="load_loreal"),
        node(load_macro_data,
             inputs={"macro_raw": "macro_raw",
                     "date_col": "params:data.macro_date_col"},
             outputs="macro_raw_parsed", name="load_macro"),
        node(impute_macro,
             inputs={"macro_data": "macro_raw_parsed",
                     "method": "params:preprocessing.interpolation_method"},
             outputs="macro_clean", name="impute_macro"),
        node(compute_log_returns,
             inputs="loreal_data",
             outputs="log_returns", name="compute_log_returns"),
        node(test_stationarity,
             inputs="log_returns",
             outputs="stationarity_report", name="test_stationarity"),
    ])


def _feature_pipeline() -> Pipeline:
    return pipeline([
        node(compute_har_features,
             inputs="log_returns",
             outputs="har_features", name="compute_har_features"),
        node(build_macro_lags,
             inputs={"macro_clean": "macro_clean",
                     "target_col": "params:data.macro_target_col"},
             outputs="macro_lags", name="build_macro_lags"),
    ])


def _model_pipeline() -> Pipeline:
    return pipeline([
        node(fit_volatility_models,
             inputs={
                 "log_returns": "log_returns",
                 "p": "params:garch.p",
                 "q": "params:garch.q",
                 "distribution": "params:garch.distribution",
                 "mean_lags": "params:garch.mean_lags",
                 "models_to_fit": "params:garch.models_to_fit",
             },
             outputs=["model_comparison", "garch_model", "gjr_garch_model", "egarch_model"],
             name="fit_volatility_models"),
        node(compute_conditional_volatility,
             inputs=["log_returns", "garch_model", "gjr_garch_model"],
             outputs="forecast_results",
             name="compute_conditional_volatility"),
    ])


def _evaluation_pipeline() -> Pipeline:
    return pipeline([
        node(compute_var_es,
             inputs={
                 "log_returns": "log_returns",
                 "garch_model": "garch_model",
                 "gjr_garch_model": "gjr_garch_model",
                 "var_confidence_levels": "params:risk.var_confidence_levels",
                 "backtest_window": "params:risk.backtest_window",
             },
             outputs="var_backtest_report",
             name="compute_var_es"),
        node(kupiec_pof_test,
             inputs={
                 "log_returns": "log_returns",
                 "garch_model": "gjr_garch_model",
                 "train_ratio": "params:data.train_ratio",
                 "backtest_window": "params:risk.backtest_window",
             },
             outputs="kupiec_results",
             name="kupiec_test"),
        node(rolling_rmse_comparison,
             inputs={
                 "log_returns": "log_returns",
                 "har_features": "har_features",
                 "train_ratio": "params:data.train_ratio",
             },
             outputs="model_comparison_rmse",
             name="rolling_rmse_comparison"),
    ])


def register_pipelines() -> dict[str, Pipeline]:
    data = _data_pipeline()
    features = _feature_pipeline()
    models = _model_pipeline()
    evaluation = _evaluation_pipeline()
    full = data + features + models + evaluation

    return {
        "__default__": full,
        "data": data,
        "features": features,
        "models": models,
        "evaluation": evaluation,
        "train": data + features + models,
    }
