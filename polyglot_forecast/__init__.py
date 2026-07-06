"""polyglot-forecast: a leakage-free time-series forecasting benchmark.

The package exposes:

* :mod:`polyglot_forecast.backtest` -- rolling-origin (expanding/sliding window)
  backtesting that is guaranteed to never leak future information.
* :mod:`polyglot_forecast.metrics`  -- standard point-forecast error metrics.
* :mod:`polyglot_forecast.models`   -- classical + ML forecasters behind one API.
* :mod:`polyglot_forecast.datasets` -- small, bundled, open time series.
* :mod:`polyglot_forecast.theilsen`  -- the reference statistical routine that is
  re-implemented identically in R, Julia and Octave/MATLAB (see ``parity/``).
"""

from .backtest import RollingOriginBacktest, BacktestResult
from .metrics import mae, rmse, mape, smape, mase
from .theilsen import theil_sen, TheilSenLine

__all__ = [
    "RollingOriginBacktest",
    "BacktestResult",
    "mae",
    "rmse",
    "mape",
    "smape",
    "mase",
    "theil_sen",
    "TheilSenLine",
    "__version__",
]

__version__ = "0.1.0"
