"""Forecasting models behind a single, minimal fit/predict API.

Every model implements :class:`~polyglot_forecast.models.base.Forecaster`:

    model.fit(y_train)          # y_train: 1-D array of past observations
    yhat = model.predict(h)     # h: forecast horizon -> array of length h

Models never see anything beyond ``y_train`` at fit time, which is what makes
the rolling-origin backtest leakage-free by construction.
"""

from .base import Forecaster
from .baselines import NaiveForecaster, SeasonalNaiveForecaster, DriftForecaster
from .theilsen_model import TheilSenForecaster
from .expsmoothing import ExponentialSmoothingForecaster
from .ml import LinearRegressionForecaster, RandomForestForecaster

__all__ = [
    "Forecaster",
    "NaiveForecaster",
    "SeasonalNaiveForecaster",
    "DriftForecaster",
    "TheilSenForecaster",
    "ExponentialSmoothingForecaster",
    "LinearRegressionForecaster",
    "RandomForestForecaster",
    "default_registry",
]


def default_registry(seasonality: int = 1):
    """Return a fresh dict of ``name -> model instance`` for the benchmark.

    A new dict of fresh, unfitted models is returned on every call so that a
    caller can safely fit them per-fold without cross-contamination.
    """
    models = {
        "Naive": NaiveForecaster(),
        "Drift": DriftForecaster(),
        "TheilSen": TheilSenForecaster(),
        "ETS": ExponentialSmoothingForecaster(),
        "LinReg": LinearRegressionForecaster(n_lags=max(2, seasonality)),
        "RandomForest": RandomForestForecaster(n_lags=max(2, seasonality)),
    }
    if seasonality > 1:
        models["SeasonalNaive"] = SeasonalNaiveForecaster(season_length=seasonality)
    return models
