"""polyglot-forecast: a leakage-free time-series forecasting benchmark.

The package exposes:

* :mod:`polyglot_forecast.backtest` -- rolling-origin (expanding/sliding window)
  backtesting that is guaranteed to never leak future information, with per-fold
  dispersion, a paired-bootstrap significance test, and split-conformal
  prediction intervals.
* :mod:`polyglot_forecast.metrics`  -- point + interval forecast error metrics.
* :mod:`polyglot_forecast.models`   -- classical + ML forecasters behind one API.
* :mod:`polyglot_forecast.datasets` -- small, bundled, open time series.
* :mod:`polyglot_forecast.theilsen`  -- the reference statistical routine that is
  re-implemented identically in R, Julia and Octave/MATLAB (see ``parity/``).
"""

from .backtest import (
    BacktestResult,
    RollingOriginBacktest,
    conformal_intervals,
)
from .metrics import (
    coverage,
    interval_score,
    mae,
    mape,
    mase,
    pinball_loss,
    rmse,
    smape,
)
from .theilsen import TheilSenLine, theil_sen

__all__ = [
    "RollingOriginBacktest",
    "BacktestResult",
    "conformal_intervals",
    "mae",
    "rmse",
    "mape",
    "smape",
    "mase",
    "pinball_loss",
    "coverage",
    "interval_score",
    "theil_sen",
    "TheilSenLine",
    "__version__",
]

__version__ = "0.2.0"
