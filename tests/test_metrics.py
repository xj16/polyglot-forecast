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


def test_mase_seasonality_scale():
    # seasonal-naive scale on [1,5,1,5,...] with m=2 is 0 -> NaN (perfectly
    # periodic training). With m=1 the scale is the mean |lag-1 diff| = 4.
    train = np.array([1.0, 5.0, 1.0, 5.0, 1.0, 5.0])
    yt = np.array([1.0, 5.0])
    yp = np.array([5.0, 1.0])  # 4 off each -> MAE 4
    assert np.isnan(metrics.mase(yt, yp, train, seasonality=2))
    assert metrics.mase(yt, yp, train, seasonality=1) == pytest.approx(1.0)


def test_mase_falls_back_when_training_too_short_for_season():
    # Only 3 points but seasonality 12 -> falls back to lag-1 scaling.
    train = np.array([1.0, 2.0, 3.0])
    yt = np.array([4.0])
    yp = np.array([5.0])
    # lag-1 scale = mean(|1|,|1|) = 1 ; MAE = 1 -> MASE 1
    assert metrics.mase(yt, yp, train, seasonality=12) == pytest.approx(1.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        metrics.rmse([], [])
