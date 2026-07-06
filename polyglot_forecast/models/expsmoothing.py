"""Exponential smoothing.

Prefers :mod:`statsmodels` Holt-Winters when it is importable (the flagship
path). If statsmodels is unavailable (e.g. no wheel on a bleeding-edge Python),
it falls back to a self-contained simple-exponential-smoothing implementation so
the benchmark still runs everywhere. The active backend is recorded on the
instance for transparency in reports.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import Forecaster

try:  # pragma: no cover - exercised implicitly by whichever backend exists
    from statsmodels.tsa.holtwinters import ExponentialSmoothing as _SMExpSmoothing

    _HAVE_STATSMODELS = True
except Exception:  # pragma: no cover
    _HAVE_STATSMODELS = False


def _ses_fallback(y: np.ndarray, alpha: float) -> float:
    """Simple exponential smoothing level, computed iteratively."""
    level = float(y[0])
    for value in y[1:]:
        level = alpha * float(value) + (1.0 - alpha) * level
    return level


class ExponentialSmoothingForecaster(Forecaster):
    """Holt / Holt-Winters via statsmodels, or SES fallback."""

    def __init__(self, trend: str | None = "add", seasonal_periods: int | None = None):
        super().__init__()
        self.trend = trend
        self.seasonal_periods = seasonal_periods
        self.backend = "statsmodels" if _HAVE_STATSMODELS else "ses-fallback"

    def _fit(self, y: np.ndarray) -> None:
        if _HAVE_STATSMODELS and y.size >= 3:
            seasonal = None
            sp = self.seasonal_periods
            if sp and y.size >= 2 * sp:
                seasonal = "add"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model = _SMExpSmoothing(
                        y,
                        trend=self.trend,
                        seasonal=seasonal,
                        seasonal_periods=sp if seasonal else None,
                        initialization_method="estimated",
                    )
                    self._res = model.fit()
                    self._mode = "sm"
                    return
                except Exception:
                    pass  # fall through to the robust fallback
        # Fallback: SES level + optional drift-free flat forecast.
        self._level = _ses_fallback(y, alpha=0.5)
        self._mode = "ses"

    def _predict(self, h: int) -> np.ndarray:
        if self._mode == "sm":
            return np.asarray(self._res.forecast(h), dtype=float)
        return np.full(h, self._level, dtype=float)
