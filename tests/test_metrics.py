import numpy as np
import pytest

from polyglot_forecast import metrics


def test_perfect_forecast_zero_error():
    y = np.array([1.0, 2.0, 3.0])
    assert metrics.mae(y, y) == 0.0
    assert metrics.rmse(y, y) == 0.0
    assert metrics.mape(y, y) == 0.0
    assert metrics.smape(y, y) == 0.0


def test_known_values():
    yt = np.array([1.0, 2.0, 3.0, 4.0])
    yp = np.array([1.0, 2.0, 3.0, 5.0])  # one unit off on the last
    assert metrics.mae(yt, yp) == pytest.approx(0.25)
    assert metrics.rmse(yt, yp) == pytest.approx(0.5)


def test_mape_ignores_zero_actuals():
    yt = np.array([0.0, 2.0])
    yp = np.array([1.0, 3.0])
    # only the second term counts: |2-3|/2 = 0.5 -> 50%
    assert metrics.mape(yt, yp) == pytest.approx(50.0)


def test_smape_range():
    yt = np.array([1.0, 2.0])
    yp = np.array([2.0, 1.0])
    val = metrics.smape(yt, yp)
    assert 0.0 <= val <= 200.0


def test_mase_beats_naive():
    train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    yt = np.array([6.0, 7.0])
    yp = np.array([6.0, 7.0])  # perfect
    assert metrics.mase(yt, yp, train, seasonality=1) == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        metrics.rmse([], [])
