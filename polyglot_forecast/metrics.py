"""Point- and interval-forecast error metrics.

Point metrics take 1-D array-likes ``y_true`` and ``y_pred`` of equal length
and return a single float. They are NaN-safe in the sense that they raise on
shape mismatch and empty input rather than silently returning garbage.

Two families are exported:

* **Simple metrics** -- ``(y_true, y_pred) -> float`` (MAE, RMSE, MAPE, sMAPE).
  These are collected in :data:`METRICS`.
* **Scaled / interval metrics** -- these need extra context (the training
  series for MASE; a prediction interval for coverage / pinball). They cannot
  fit the simple two-argument shape, so the backtester supplies the context.
  MASE is registered in :data:`SCALED_METRICS` and wired in by
  :class:`~polyglot_forecast.backtest.RollingOriginBacktest`.
"""

from __future__ import annotations

import numpy as np


def _prep(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: {yt.shape} vs {yp.shape}")
    if yt.size == 0:
        raise ValueError("empty input")
    return yt, yp


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    yt, yp = _prep(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    yt, yp = _prep(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mape(y_true, y_pred) -> float:
    """Mean absolute percentage error (%). Ignores exact-zero actuals."""
    yt, yp = _prep(y_true, y_pred)
    mask = yt != 0.0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE (%), in the 0..200 convention. Zero-denominator terms skipped."""
    yt, yp = _prep(y_true, y_pred)
    denom = np.abs(yt) + np.abs(yp)
    mask = denom != 0.0
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(yp[mask] - yt[mask]) / denom[mask]) * 100.0)


def mase(y_true, y_pred, y_train, seasonality: int = 1) -> float:
    """Mean absolute scaled error.

    Scales MAE by the in-sample MAE of a (seasonal) naive forecast on
    ``y_train``. A MASE below 1 beats that naive baseline; a MASE above 1 is
    worse than simply repeating the value one season ago. Because the scale is
    the same for every model on a given fold, MASE is comparable *across
    series* -- which plain MAE/RMSE are not.
    """
    yt, yp = _prep(y_true, y_pred)
    tr = np.asarray(y_train, dtype=float)
    m = int(seasonality) if seasonality and seasonality >= 1 else 1
    if tr.size <= m:
        # Not enough history for a seasonal-naive scale; fall back to lag-1.
        m = 1
        if tr.size <= m:
            raise ValueError("training series too short to scale MASE")
    naive_errors = np.abs(tr[m:] - tr[:-m])
    scale = float(np.mean(naive_errors))
    if scale == 0.0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)) / scale)


# -- interval metrics -------------------------------------------------------
def pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Pinball (quantile) loss at ``quantile`` in (0, 1).

    The proper scoring rule for a single quantile forecast: it penalises
    under- and over-prediction asymmetrically so that minimising it recovers
    the true conditional quantile. Averaging the pinball loss at the lower and
    upper interval quantiles gives an interval score.
    """
    yt, yp = _prep(y_true, y_pred)
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    diff = yt - yp
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def coverage(y_true, lower, upper) -> float:
    """Empirical coverage: fraction of actuals inside ``[lower, upper]`` (0..1).

    A well-calibrated 90% interval should cover ~0.90 of the time. Coverage far
    below the nominal level means the intervals are too narrow (over-confident);
    far above means they are needlessly wide.
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lower and upper must share a shape")
    if yt.size == 0:
        raise ValueError("empty input")
    inside = (yt >= lo) & (yt <= hi)
    return float(np.mean(inside))


def interval_score(y_true, lower, upper, alpha: float) -> float:
    """Winkler / interval score for a central (1-alpha) prediction interval.

    Rewards narrow intervals but adds a sharp penalty, scaled by ``2/alpha``,
    for every actual that falls outside the band. Lower is better. This is the
    standard proper scoring rule for interval forecasts (Gneiting & Raftery).
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lower and upper must share a shape")
    if yt.size == 0:
        raise ValueError("empty input")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    width = hi - lo
    below = (2.0 / alpha) * np.maximum(lo - yt, 0.0)
    above = (2.0 / alpha) * np.maximum(yt - hi, 0.0)
    return float(np.mean(width + below + above))


# Simple two-argument point metrics consumed directly by the backtester.
METRICS = {
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape,
    "sMAPE": smape,
}

# Scaled metrics that additionally need the fold's training slice. The
# backtester binds ``y_train`` (and the series seasonality) before calling.
SCALED_METRICS = {
    "MASE": mase,
}
