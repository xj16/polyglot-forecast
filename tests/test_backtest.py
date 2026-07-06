import numpy as np
import pytest

from polyglot_forecast.backtest import RollingOriginBacktest
from polyglot_forecast.models.base import Forecaster


class _LeakageSpy(Forecaster):
    """A forecaster that records the largest training length / value it ever saw.

    The backtest test asserts that at each origin the model only ever received
    data strictly before that origin -- i.e. no future leakage.
    """

    def __init__(self):
        super().__init__()
        self.seen_max_index = -1
        self.seen_train_sizes = []

    def _fit(self, y):
        self.seen_train_sizes.append(y.size)
        self._last = float(y[-1])

    def _predict(self, h):
        return np.full(h, self._last, dtype=float)


def test_origins_schedule():
    bt = RollingOriginBacktest(horizon=2, initial_train_size=3, step=1)
    # n=8 -> last valid origin = 8-2 = 6 ; origins 3,4,5,6
    assert bt.origins(8) == [3, 4, 5, 6]


def test_origins_empty_when_too_short():
    bt = RollingOriginBacktest(horizon=5, initial_train_size=10, step=1)
    assert bt.origins(12) == []


def test_no_future_leakage():
    # Monotonic series: if any fold leaked a future value, the naive last-value
    # forecast at that origin would exceed the true value at the origin.
    y = np.arange(1, 31, dtype=float)  # 1..30
    bt = RollingOriginBacktest(horizon=3, initial_train_size=5, step=1)
    spy = _LeakageSpy()
    result = bt.run(y, {"spy": spy})
    folds = result.per_model_folds["spy"]
    for f in folds:
        # The forecast is the last training value, which for this series equals
        # y[origin-1] == origin. Every predicted value must be <= that, never a
        # future (larger) value.
        assert np.all(f.y_pred == f.origin)
        assert f.train_size == f.origin  # expanding window
        # And the true future values are strictly greater -> no leak.
        assert np.all(f.y_true > f.y_pred)


def test_sliding_window_size_fixed():
    y = np.arange(1, 41, dtype=float)
    bt = RollingOriginBacktest(
        horizon=1, initial_train_size=10, step=1, window="sliding", window_size=10
    )
    spy = _LeakageSpy()
    result = bt.run(y, {"spy": spy})
    for f in result.per_model_folds["spy"]:
        assert f.train_size == 10  # never grows


def test_summary_and_ranking():
    y = np.sin(np.linspace(0, 12, 80)) * 5 + np.linspace(0, 10, 80) + 20
    from polyglot_forecast.models import default_registry

    bt = RollingOriginBacktest(horizon=4, initial_train_size=24, step=2)
    result = bt.run(y, default_registry(seasonality=12))
    summary = result.summary()
    assert set(summary) == set(result.per_model_folds)
    ranking = result.ranking(by="MAE")
    # ranking is sorted ascending
    vals = [v for _, v in ranking]
    assert vals == sorted(vals)


def test_too_short_raises():
    bt = RollingOriginBacktest(horizon=3, initial_train_size=10)
    with pytest.raises(ValueError):
        bt.run(np.arange(5.0), {"spy": _LeakageSpy()})
