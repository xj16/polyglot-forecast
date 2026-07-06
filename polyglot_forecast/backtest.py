"""Leakage-free rolling-origin (a.k.a. time-series cross-validation) backtesting.

The central guarantee: **a model is only ever shown data strictly before the
point it is asked to forecast.** Each fold trains on ``y[:origin]`` and scores
against ``y[origin:origin+h]``. The origin walks forward across the series, so a
model is evaluated on many out-of-sample windows -- the honest way to compare
forecasters.

Two window modes are supported:

* ``expanding`` (default): the training window grows as the origin advances.
* ``sliding``: the training window is a fixed-length window ending at the origin.

The class is deliberately model-agnostic -- it accepts anything implementing the
:class:`~polyglot_forecast.models.base.Forecaster` interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping

import numpy as np

from .metrics import METRICS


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
    per_model_folds: Dict[str, List[FoldResult]] = field(default_factory=dict)

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Mean of each metric across folds, per model."""
        out: Dict[str, Dict[str, float]] = {}
        for model_name, folds in self.per_model_folds.items():
            if not folds:
                continue
            metric_names = folds[0].scores.keys()
            out[model_name] = {
                m: float(np.mean([f.scores[m] for f in folds])) for m in metric_names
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
    """

    def __init__(
        self,
        horizon: int = 1,
        initial_train_size: int = 24,
        step: int = 1,
        window: str = "expanding",
        window_size: int | None = None,
        metrics: Mapping[str, Callable] | None = None,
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
        self.metrics = dict(metrics) if metrics is not None else dict(METRICS)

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

        result = BacktestResult(horizon=self.horizon, window=self.window)
        for name in models:
            result.per_model_folds[name] = []

        for origin in origins:
            y_train = self._train_slice(y, origin)
            y_future = y[origin : origin + self.horizon]
            for name, model in models.items():
                model.fit(y_train)
                y_pred = model.predict(self.horizon)
                scores = {
                    m: float(fn(y_future, y_pred)) for m, fn in self.metrics.items()
                }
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
