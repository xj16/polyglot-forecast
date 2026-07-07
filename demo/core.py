"""Pure-numpy forecasting core for the in-browser (Pyodide) demo.

This is a dependency-light mirror of the ``polyglot_forecast`` package: the
leakage-free rolling-origin backtester, the point metrics + MASE, the classical
baselines, the Theil-Sen robust-trend forecaster, a pure-numpy autoregressive
OLS ("LinReg"), a simple exponential-smoothing "ETS", and split-conformal
prediction intervals. It deliberately avoids scikit-learn and statsmodels so it
runs under Pyodide (which ships numpy) with nothing else to install.

The *algorithms* here are identical to the packaged library; only the ML/ETS
backends are simplified to their pure-numpy equivalents so the whole thing runs
in a browser tab. The leakage guarantee -- a model only ever sees ``y[:origin]``
-- is exactly the same construction the packaged backtester uses.
"""

import numpy as np


# -- metrics ----------------------------------------------------------------
def mae(yt, yp):
    return float(np.mean(np.abs(yt - yp)))


def rmse(yt, yp):
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mape(yt, yp):
    mask = yt != 0.0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def smape(yt, yp):
    denom = np.abs(yt) + np.abs(yp)
    mask = denom != 0.0
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(yp[mask] - yt[mask]) / denom[mask]) * 100.0)


def mase(yt, yp, y_train, seasonality=1):
    tr = np.asarray(y_train, dtype=float)
    m = int(seasonality) if seasonality and seasonality >= 1 else 1
    if tr.size <= m:
        m = 1
        if tr.size <= m:
            return float("nan")
    scale = float(np.mean(np.abs(tr[m:] - tr[:-m])))
    if scale == 0.0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)) / scale)


METRICS = {"MAE": mae, "RMSE": rmse, "MAPE": mape, "sMAPE": smape}


# -- Theil-Sen (vectorised, identical to the library) -----------------------
def _median(values):
    s = np.sort(np.asarray(values, dtype=float))
    n = s.size
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return float(0.5 * (s[mid - 1] + s[mid]))


def theil_sen(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    ii, jj = np.triu_indices(n, k=1)
    dx = x[jj] - x[ii]
    dy = y[jj] - y[ii]
    mask = dx != 0.0
    slope = _median(dy[mask] / dx[mask])
    intercept = _median(y - slope * x)
    return slope, intercept


# -- forecasters ------------------------------------------------------------
class Naive:
    name = "Naive"

    def fit(self, y):
        self._last = float(y[-1])
        return self

    def predict(self, h):
        return np.full(h, self._last, dtype=float)


class SeasonalNaive:
    name = "SeasonalNaive"

    def __init__(self, m):
        self.m = int(m)

    def fit(self, y):
        if y.size < self.m:
            self._season = np.full(self.m, y[-1], dtype=float)
        else:
            self._season = y[-self.m:].astype(float)
        return self

    def predict(self, h):
        reps = int(np.ceil(h / self.m))
        return np.tile(self._season, reps)[:h]


class Drift:
    name = "Drift"

    def fit(self, y):
        self._last = float(y[-1])
        self._slope = (float(y[-1]) - float(y[0])) / (y.size - 1) if y.size >= 2 else 0.0
        return self

    def predict(self, h):
        return self._last + self._slope * np.arange(1, h + 1, dtype=float)


class TheilSen:
    name = "TheilSen"

    def fit(self, y):
        self._n = y.size
        self._slope, self._intercept = theil_sen(np.arange(y.size, dtype=float), y)
        return self

    def predict(self, h):
        t = np.arange(self._n, self._n + h, dtype=float)
        return self._slope * t + self._intercept


class LinReg:
    """Autoregressive OLS on lagged features via the normal equations."""

    name = "LinReg"

    def __init__(self, n_lags=3):
        self.n_lags = int(n_lags)

    def fit(self, y):
        self._history = y.copy()
        p = min(self.n_lags, max(1, y.size - 1))
        self._p = p
        rows, target = [], []
        for t in range(p, y.size):
            rows.append(y[t - p:t])
            target.append(y[t])
        if len(rows) < 2:
            self._beta = None
            return self
        X = np.asarray(rows, dtype=float)
        X = np.hstack([np.ones((X.shape[0], 1)), X])  # intercept
        b = np.asarray(target, dtype=float)
        # least squares via lstsq (robust to rank deficiency)
        self._beta, *_ = np.linalg.lstsq(X, b, rcond=None)
        return self

    def predict(self, h):
        if self._beta is None:
            return np.full(h, float(self._history[-1]), dtype=float)
        window = list(self._history[-self._p:].astype(float))
        preds = []
        for _ in range(h):
            x = np.concatenate([[1.0], np.asarray(window[-self._p:], dtype=float)])
            yhat = float(x @ self._beta)
            preds.append(yhat)
            window.append(yhat)
        return np.asarray(preds, dtype=float)


class ETS:
    """Holt's linear (level + trend) exponential smoothing, pure numpy."""

    name = "ETS"

    def __init__(self, alpha=0.5, beta=0.1):
        self.alpha = alpha
        self.beta = beta

    def fit(self, y):
        level = float(y[0])
        trend = float(y[1] - y[0]) if y.size >= 2 else 0.0
        for v in y[1:]:
            prev_level = level
            level = self.alpha * float(v) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - prev_level) + (1 - self.beta) * trend
        self._level = level
        self._trend = trend
        return self

    def predict(self, h):
        return self._level + self._trend * np.arange(1, h + 1, dtype=float)


def default_models(seasonality):
    models = {
        "Naive": Naive(),
        "Drift": Drift(),
        "TheilSen": TheilSen(),
        "ETS": ETS(),
        "LinReg": LinReg(n_lags=max(2, seasonality)),
    }
    if seasonality > 1:
        models["SeasonalNaive"] = SeasonalNaive(seasonality)
    return models


# -- rolling-origin backtest ------------------------------------------------
def origins(n, horizon, initial, step):
    last_valid = n - horizon
    if last_valid < initial:
        return []
    return list(range(initial, last_valid + 1, step))


def train_slice(y, origin, window, window_size):
    if window == "expanding":
        return y[:origin]
    start = max(0, origin - window_size)
    return y[start:origin]


def backtest(y, models, horizon, initial, step, window, window_size, seasonality):
    """Return per-model fold records and a summary.

    Records carry the origin, the y_true / y_pred for the fold, and the scores,
    so the front-end can *animate* the origin walking forward and draw the
    forecast-vs-actual at each step.
    """
    y = np.asarray(y, dtype=float)
    os_ = origins(y.size, horizon, initial, step)
    per_model = {name: [] for name in models}
    for origin in os_:
        ytr = train_slice(y, origin, window, window_size)
        yfut = y[origin:origin + horizon]
        for name, model in models.items():
            model.fit(ytr)
            yp = model.predict(horizon)
            scores = {m: float(fn(yfut, yp)) for m, fn in METRICS.items()}
            scores["MASE"] = mase(yfut, yp, ytr, seasonality)
            per_model[name].append({
                "origin": int(origin),
                "train_size": int(ytr.size),
                "y_true": [float(v) for v in yfut],
                "y_pred": [float(v) for v in yp],
                "scores": scores,
            })
    return per_model, os_


def summarize(per_model):
    metric_names = ["MAE", "RMSE", "MAPE", "sMAPE", "MASE"]
    out = {}
    for name, folds in per_model.items():
        if not folds:
            continue
        row = {}
        for m in metric_names:
            vals = np.asarray([f["scores"][m] for f in folds], dtype=float)
            finite = vals[np.isfinite(vals)]
            row[m] = float(np.mean(finite)) if finite.size else float("nan")
            row[m + "_std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        out[name] = row
    return out


def significance_vs(per_model, baseline, metric="MAE", n_boot=1500, seed=0):
    if baseline not in per_model:
        return {}
    base = np.asarray([f["scores"][metric] for f in per_model[baseline]], dtype=float)
    rng = np.random.default_rng(seed)
    out = {}
    for name, folds in per_model.items():
        if name == baseline:
            continue
        cur = np.asarray([f["scores"][metric] for f in folds], dtype=float)
        k = min(cur.size, base.size)
        diff = cur[:k] - base[:k]
        diff = diff[np.isfinite(diff)]
        if diff.size < 2:
            continue
        mean_diff = float(np.mean(diff))
        idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
        boot = diff[idx].mean(axis=1)
        if mean_diff < 0:
            p = 2.0 * float(np.mean(boot >= 0.0))
        else:
            p = 2.0 * float(np.mean(boot <= 0.0))
        p = min(1.0, p)
        out[name] = {"mean_diff": mean_diff, "p_value": p,
                     "better": bool(mean_diff < 0 and p < 0.05)}
    return out


def conformal(y, model, horizon, initial, step, window, window_size, alpha=0.1):
    y = np.asarray(y, dtype=float)
    os_ = origins(y.size, horizon, initial, step)
    if len(os_) < 2:
        return None
    resid = [[] for _ in range(horizon)]
    for origin in os_:
        ytr = train_slice(y, origin, window, window_size)
        yfut = y[origin:origin + horizon]
        model.fit(ytr)
        yp = model.predict(horizon)
        for k in range(horizon):
            resid[k].append(float(yfut[k] - yp[k]))
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    model.fit(y)
    point = model.predict(horizon)
    lower = np.empty(horizon)
    upper = np.empty(horizon)
    for k in range(horizon):
        r = np.asarray(resid[k], dtype=float)
        lower[k] = point[k] + float(np.quantile(r, lo_q))
        upper[k] = point[k] + float(np.quantile(r, hi_q))
    return ([float(v) for v in point],
            [float(v) for v in lower],
            [float(v) for v in upper])
