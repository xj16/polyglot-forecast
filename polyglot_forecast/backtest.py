"""Leakage-free rolling-origin (a.k.a. time-series cross-validation) backtesting.

The central guarantee: **a model is only ever shown data strictly before the
point it is asked to forecast.** Each fold trains on ``y[:origin]`` and scores
against ``y[origin:origin+h]``. The origin walks forward across the series, so a
model is evaluated on many out-of-sample windows -- the honest way to compare
forecasters.

Two window modes are supported:

* ``expanding`` (default): the training window grows as the origin advances.
* ``sliding``: the training window is a fixed-length window ending at the origin.

Beyond point metrics, the result object exposes the *dispersion* of each metric
across folds (std / IQR) and a paired-bootstrap significance test of each model
against a chosen baseline -- so "LinReg beats SeasonalNaive" comes with a
p-value instead of being asserted from two unqualified means.

The class is deliberately model-agnostic -- it accepts anything implementing the
:class:`~polyglot_forecast.models.base.Forecaster` interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .metrics import METRICS, SCALED_METRICS


@dataclass
class FoldResult:
    """One (model, origin) evaluation."""

    origin: int
    train_size: int
    horizon: int
    y_true: np.ndarray
    y_pred: np.ndarray
    scores: Dict[str, float]


@dataclass
class BacktestResult:
    """Aggregated backtest across all folds and models."""

    horizon: int
    window: str
    seasonality: int = 1
    per_model_folds: Dict[str, List[FoldResult]] = field(default_factory=dict)

    # -- central tendency ---------------------------------------------------
    def summary(self) -> Dict[str, Dict[str, float]]:
        """Mean of each metric across folds, per model (NaN folds ignored)."""
        out: Dict[str, Dict[str, float]] = {}
        for model_name, folds in self.per_model_folds.items():
            if not folds:
                continue
            metric_names = folds[0].scores.keys()
            row: Dict[str, float] = {}
            for m in metric_names:
                vals = np.asarray([f.scores[m] for f in folds], dtype=float)
                finite = vals[np.isfinite(vals)]
                row[m] = float(np.mean(finite)) if finite.size else float("nan")
            out[model_name] = row
        return out

    def metric_series(self, model: str, metric: str) -> np.ndarray:
        """Per-fold values of ``metric`` for ``model`` (1-D array)."""
        folds = self.per_model_folds.get(model, [])
        return np.asarray([f.scores[metric] for f in folds], dtype=float)

    # -- dispersion ---------------------------------------------------------
    def dispersion(self, metric: str = "MAE") -> Dict[str, Dict[str, float]]:
        """Per-model spread of ``metric`` across folds.

        Returns, per model, the mean, standard deviation, and the 25th/75th
        percentiles (an IQR band). A benchmark that reports only means hides
        whether one model's edge is stable or a single lucky fold.
        """
        out: Dict[str, Dict[str, float]] = {}
        for model_name in self.per_model_folds:
            vals = self.metric_series(model_name, metric)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            out[model_name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "q25": float(np.percentile(vals, 25)),
                "q75": float(np.percentile(vals, 75)),
                "n": int(vals.size),
            }
        return out

    def ranking(self, by: str = "MAE") -> List[tuple[str, float]]:
        """Models sorted ascending by the mean of metric ``by``."""
        summary = self.summary()
        ranked = sorted(
            ((name, scores[by]) for name, scores in summary.items() if by in scores),
            key=lambda kv: kv[1],
        )
        return ranked

    # -- significance vs a baseline ----------------------------------------
    def significance_vs(
        self,
        baseline: str,
        metric: str = "MAE",
        n_boot: int = 2000,
        seed: int = 0,
    ) -> Dict[str, Dict[str, float]]:
        """Paired bootstrap of each model's per-fold loss against ``baseline``.

        For every model we form the per-fold loss difference
        ``d_i = loss_model[i] - loss_baseline[i]`` over the shared folds and
        bootstrap-resample the folds ``n_boot`` times. The reported
        ``p_value`` is the two-sided probability that the mean difference is
        >= 0 (i.e. the model is *not* better than the baseline); ``mean_diff``
        is negative when the model beats the baseline. ``better`` is True when
        ``mean_diff < 0`` and ``p_value < 0.05``.

        This is a distribution-free stand-in for a Diebold-Mariano test that
        makes no normality assumption -- appropriate for the small,
        autocorrelated fold counts a rolling-origin backtest produces.
        """
        if baseline not in self.per_model_folds:
            raise KeyError(f"unknown baseline model {baseline!r}")
        base = self.metric_series(baseline, metric)
        rng = np.random.default_rng(seed)
        out: Dict[str, Dict[str, float]] = {}
        for model_name in self.per_model_folds:
            if model_name == baseline:
                continue
            cur = self.metric_series(model_name, metric)
            k = min(cur.size, base.size)
            if k < 2:
                continue
            diff = cur[:k] - base[:k]
            finite = np.isfinite(diff)
            diff = diff[finite]
            if diff.size < 2:
                continue
            mean_diff = float(np.mean(diff))
            idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
            boot_means = diff[idx].mean(axis=1)
            # Two-sided p: how often the resampled mean crosses zero away from
            # the observed direction.
            if mean_diff < 0:
                p = 2.0 * float(np.mean(boot_means >= 0.0))
            else:
                p = 2.0 * float(np.mean(boot_means <= 0.0))
            p = min(1.0, p)
            out[model_name] = {
                "mean_diff": mean_diff,
                "p_value": p,
                "better": bool(mean_diff < 0.0 and p < 0.05),
            }
        return out

    def to_frame(self):
        """Return the per-model summary as a pandas DataFrame (rows = models)."""
        import pandas as pd

        return pd.DataFrame(self.summary()).T.sort_index()


class RollingOriginBacktest:
    """Rolling-origin backtest driver.

    Parameters
    ----------
    horizon:
        Number of steps ahead to forecast in each fold.
    initial_train_size:
        Size of the first training window (the first origin). Must be >= 2.
    step:
        How far the origin advances between folds.
    window:
        ``"expanding"`` or ``"sliding"``.
    window_size:
        Required for ``sliding``; the fixed training length.
    metrics:
        Mapping of metric-name -> callable ``(y_true, y_pred) -> float``.
        Defaults to MAE/RMSE/MAPE/sMAPE.
    seasonality:
        Seasonal period used to scale MASE (the seasonal-naive in-sample MAE).
        ``1`` scales against a lag-1 naive.
    scaled_metrics:
        Metrics that also need the fold's training slice, of the shape
        ``(y_true, y_pred, y_train, seasonality) -> float``. Defaults to MASE.
        Pass ``{}`` to disable.
    """

    def __init__(
        self,
        horizon: int = 1,
        initial_train_size: int = 24,
        step: int = 1,
        window: str = "expanding",
        window_size: int | None = None,
        metrics: Mapping[str, Callable] | None = None,
        seasonality: int = 1,
        scaled_metrics: Mapping[str, Callable] | None = None,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if initial_train_size < 2:
            raise ValueError("initial_train_size must be >= 2")
        if step < 1:
            raise ValueError("step must be >= 1")
        if window not in ("expanding", "sliding"):
            raise ValueError("window must be 'expanding' or 'sliding'")
        if window == "sliding":
            if window_size is None:
                window_size = initial_train_size
            if window_size < 2:
                raise ValueError("window_size must be >= 2")
        self.horizon = int(horizon)
        self.initial_train_size = int(initial_train_size)
        self.step = int(step)
        self.window = window
        self.window_size = window_size
        self.seasonality = max(1, int(seasonality))
        self.metrics = dict(metrics) if metrics is not None else dict(METRICS)
        self.scaled_metrics = (
            dict(scaled_metrics)
            if scaled_metrics is not None
            else dict(SCALED_METRICS)
        )

    # -- origin schedule ----------------------------------------------------
    def origins(self, n: int) -> List[int]:
        """Return the list of forecast origins for a series of length ``n``.

        An origin ``o`` is valid when there is both enough history to train and
        a full horizon of future values to score against, i.e.
        ``initial_train_size <= o <= n - horizon``.
        """
        last_valid = n - self.horizon
        if last_valid < self.initial_train_size:
            return []
        return list(range(self.initial_train_size, last_valid + 1, self.step))

    def _train_slice(self, y: np.ndarray, origin: int) -> np.ndarray:
        if self.window == "expanding":
            return y[:origin]
        start = max(0, origin - self.window_size)
        return y[start:origin]

    def _score(
        self, y_future: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray
    ) -> Dict[str, float]:
        scores = {m: float(fn(y_future, y_pred)) for m, fn in self.metrics.items()}
        for m, fn in self.scaled_metrics.items():
            try:
                scores[m] = float(
                    fn(y_future, y_pred, y_train, seasonality=self.seasonality)
                )
            except (ValueError, TypeError):
                scores[m] = float("nan")
        return scores

    # -- run ----------------------------------------------------------------
    def run(
        self,
        y,
        models: Mapping[str, "object"],
    ) -> BacktestResult:
        """Backtest every model in ``models`` on series ``y``.

        ``models`` maps a display name to an *unfitted* Forecaster instance. A
        fresh clone-like reset is not needed because each fold calls ``.fit``
        with the fold's training slice, fully overwriting prior state.
        """
        y = np.asarray(y, dtype=float).ravel()
        n = y.size
        origins = self.origins(n)
        if not origins:
            raise ValueError(
                "series too short for the requested horizon / initial_train_size"
            )

        result = BacktestResult(
            horizon=self.horizon, window=self.window, seasonality=self.seasonality
        )
        for name in models:
            result.per_model_folds[name] = []

        for origin in origins:
            y_train = self._train_slice(y, origin)
            y_future = y[origin : origin + self.horizon]
            for name, model in models.items():
                model.fit(y_train)
                y_pred = model.predict(self.horizon)
                scores = self._score(y_future, y_pred, y_train)
                result.per_model_folds[name].append(
                    FoldResult(
                        origin=origin,
                        train_size=y_train.size,
                        horizon=self.horizon,
                        y_true=y_future.copy(),
                        y_pred=y_pred.copy(),
                        scores=scores,
                    )
                )
        return result


def conformal_intervals(
    y,
    model,
    horizon: int,
    initial_train_size: int,
    step: int = 1,
    window: str = "expanding",
    window_size: Optional[int] = None,
    alpha: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split-conformal prediction interval for a single model, one final fit.

    Walks the same leakage-free rolling origin as the backtester to collect
    per-horizon out-of-sample residuals ``r_{k} = y_true - y_pred`` at each
    step ``k = 1..horizon``. It then refits the model on the full series and
    forms a symmetric interval

        [ yhat_k + q_{alpha/2}(r_k),  yhat_k + q_{1-alpha/2}(r_k) ]

    where the quantiles are taken over the collected residuals *for that step*.
    Because every residual comes from a forecast the model made without seeing
    the target, the interval is conformal / distribution-free -- no Gaussian
    assumption. Returns ``(point, lower, upper, empirical_coverage_by_step)``.

    ``empirical_coverage_by_step`` reports, per horizon step, the fraction of
    collected folds whose actual fell within the residual band -- a quick
    calibration read-out.
    """
    y = np.asarray(y, dtype=float).ravel()
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    bt = RollingOriginBacktest(
        horizon=horizon,
        initial_train_size=initial_train_size,
        step=step,
        window=window,
        window_size=window_size,
    )
    origins = bt.origins(y.size)
    if len(origins) < 2:
        raise ValueError("series too short to collect conformal residuals")

    residuals = [[] for _ in range(horizon)]
    for origin in origins:
        y_train = bt._train_slice(y, origin)
        y_future = y[origin : origin + horizon]
        model.fit(y_train)
        y_pred = model.predict(horizon)
        for k in range(horizon):
            residuals[k].append(float(y_future[k] - y_pred[k]))

    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    model.fit(y)
    point = model.predict(horizon)
    lower = np.empty(horizon)
    upper = np.empty(horizon)
    cover = np.empty(horizon)
    for k in range(horizon):
        r = np.asarray(residuals[k], dtype=float)
        ql = float(np.quantile(r, lo_q))
        qh = float(np.quantile(r, hi_q))
        lower[k] = point[k] + ql
        upper[k] = point[k] + qh
        cover[k] = float(np.mean((r >= ql) & (r <= qh)))
    return point, lower, upper, cover
