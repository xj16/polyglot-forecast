"""Forecaster wrapping the polyglot Theil-Sen reference routine."""

from __future__ import annotations

import numpy as np

from ..theilsen import theil_sen
from .base import Forecaster


class TheilSenForecaster(Forecaster):
    """Robust linear-trend forecaster.

    Fits the Theil-Sen line to ``(t, y)`` where ``t = 0, 1, ..., n-1`` and
    extrapolates it forward. Because the fit uses the median of pairwise
    slopes, a few outliers in the history barely move the forecast -- unlike
    OLS drift.
    """

    def _fit(self, y: np.ndarray) -> None:
        t = np.arange(y.size, dtype=float)
        self._n = y.size
        self._line = theil_sen(t, y)

    def _predict(self, h: int) -> np.ndarray:
        future_t = np.arange(self._n, self._n + h, dtype=float)
        return self._line.predict(future_t)
