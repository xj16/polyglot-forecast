"""Point-forecast error metrics.

All metrics take 1-D array-likes ``y_true`` and ``y_pred`` of equal length and
return a single float. They are NaN-safe in the sense that they raise on shape
mismatch and empty input rather than silently returning garbage.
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
    ``y_train``. A MASE below 1 beats the naive baseline.
    """
    yt, yp = _prep(y_true, y_pred)
    tr = np.asarray(y_train, dtype=float)
    if tr.size <= seasonality:
        raise ValueError("training series too short for the requested seasonality")
    naive_errors = np.abs(tr[seasonality:] - tr[:-seasonality])
    scale = float(np.mean(naive_errors))
    if scale == 0.0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)) / scale)


METRICS = {
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape,
    "sMAPE": smape,
}
