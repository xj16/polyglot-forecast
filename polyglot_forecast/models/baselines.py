"""Classical baseline forecasters."""

from __future__ import annotations

import numpy as np

from .base import Forecaster


class NaiveForecaster(Forecaster):
    """Repeat the last observed value across the whole horizon."""

    def _fit(self, y: np.ndarray) -> None:
        self._last = float(y[-1])

    def _predict(self, h: int) -> np.ndarray:
        return np.full(h, self._last, dtype=float)


class SeasonalNaiveForecaster(Forecaster):
    """Repeat the value observed one season ago."""

    def __init__(self, season_length: int) -> None:
        super().__init__()
        if season_length < 1:
            raise ValueError("season_length must be >= 1")
        self.season_length = int(season_length)

    def _fit(self, y: np.ndarray) -> None:
        if y.size < self.season_length:
            # Fall back to plain naive if the history is shorter than a season.
            self._season = np.full(self.season_length, y[-1], dtype=float)
        else:
            self._season = y[-self.season_length :].astype(float)

    def _predict(self, h: int) -> np.ndarray:
        reps = int(np.ceil(h / self.season_length))
        return np.tile(self._season, reps)[:h]


class DriftForecaster(Forecaster):
    """Linear extrapolation of the average per-step change (Hyndman's drift)."""

    def _fit(self, y: np.ndarray) -> None:
        self._last = float(y[-1])
        if y.size >= 2:
            self._slope = (float(y[-1]) - float(y[0])) / (y.size - 1)
        else:
            self._slope = 0.0

    def _predict(self, h: int) -> np.ndarray:
        steps = np.arange(1, h + 1, dtype=float)
        return self._last + self._slope * steps
