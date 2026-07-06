"""Machine-learning forecasters using lagged features (direct-recursive).

These wrap scikit-learn regressors. The series is turned into a supervised
learning problem with ``n_lags`` autoregressive features, the regressor is
trained on those, and multi-step forecasts are produced recursively (feeding
predictions back in as lags). All feature construction happens strictly within
``y_train`` so the backtest stays leakage-free.
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False


def _make_lag_matrix(y: np.ndarray, n_lags: int):
    """Return (X, target) where each row holds the ``n_lags`` prior values."""
    rows = []
    targets = []
    for t in range(n_lags, y.size):
        rows.append(y[t - n_lags : t])
        targets.append(y[t])
    if not rows:
        return np.empty((0, n_lags)), np.empty((0,))
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


class _SklearnLagForecaster(Forecaster):
    """Shared recursive-lag machinery for sklearn regressors."""

    def __init__(self, n_lags: int = 3):
        super().__init__()
        if n_lags < 1:
            raise ValueError("n_lags must be >= 1")
        self.n_lags = int(n_lags)
        self._estimator = None  # set by subclass _make_estimator

    def _make_estimator(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _fit(self, y: np.ndarray) -> None:
        self._history = y.copy()
        # Adapt lag count to short series so we always have training rows.
        self._eff_lags = min(self.n_lags, max(1, y.size - 1))
        X, target = _make_lag_matrix(y, self._eff_lags)
        if not _HAVE_SKLEARN or X.shape[0] < 2:
            # Degenerate: fall back to last-value persistence.
            self._estimator = None
            return
        est = self._make_estimator()
        est.fit(X, target)
        self._estimator = est

    def _predict(self, h: int) -> np.ndarray:
        if self._estimator is None:
            return np.full(h, float(self._history[-1]), dtype=float)
        window = list(self._history[-self._eff_lags :].astype(float))
        preds = []
        for _ in range(h):
            x = np.asarray(window[-self._eff_lags :], dtype=float).reshape(1, -1)
            yhat = float(self._estimator.predict(x)[0])
            preds.append(yhat)
            window.append(yhat)
        return np.asarray(preds, dtype=float)


class LinearRegressionForecaster(_SklearnLagForecaster):
    """Autoregressive ordinary least squares on lagged features."""

    def _make_estimator(self):
        return LinearRegression()


class RandomForestForecaster(_SklearnLagForecaster):
    """Autoregressive random forest on lagged features."""

    def __init__(self, n_lags: int = 3, n_estimators: int = 100, random_state: int = 0):
        super().__init__(n_lags=n_lags)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)

    def _make_estimator(self):
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=1,
        )
