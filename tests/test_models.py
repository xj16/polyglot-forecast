import numpy as np
import pytest

from polyglot_forecast.models import (
    DriftForecaster,
    ExponentialSmoothingForecaster,
    LinearRegressionForecaster,
    NaiveForecaster,
    RandomForestForecaster,
    SeasonalNaiveForecaster,
    TheilSenForecaster,
    default_registry,
)

ALL = [
    NaiveForecaster(),
    DriftForecaster(),
    TheilSenForecaster(),
    ExponentialSmoothingForecaster(),
    LinearRegressionForecaster(n_lags=3),
    RandomForestForecaster(n_lags=3, n_estimators=10),
    SeasonalNaiveForecaster(season_length=4),
]


@pytest.mark.parametrize("model", ALL, ids=lambda m: type(m).__name__)
def test_fit_predict_shape(model):
    y = np.linspace(1, 20, 40) + np.sin(np.linspace(0, 8, 40))
    model.fit(y)
    out = model.predict(5)
    assert out.shape == (5,)
    assert np.all(np.isfinite(out))


def test_naive_repeats_last():
    m = NaiveForecaster().fit(np.array([1.0, 2.0, 3.0]))
    assert list(m.predict(3)) == [3.0, 3.0, 3.0]


def test_drift_linear():
    m = DriftForecaster().fit(np.array([0.0, 2.0, 4.0, 6.0]))
    out = m.predict(2)
    # slope = 6/3 = 2 ; next two: 8, 10
    assert out == pytest.approx([8.0, 10.0])


def test_seasonal_naive_cycle():
    m = SeasonalNaiveForecaster(season_length=3).fit(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    )
    out = m.predict(5)
    assert list(out) == [4.0, 5.0, 6.0, 4.0, 5.0]


def test_theilsen_trend_forecast():
    y = 2.0 * np.arange(20, dtype=float) + 5.0
    m = TheilSenForecaster().fit(y)
    out = m.predict(3)
    # continues the perfect line: y[20], y[21], y[22]
    assert out == pytest.approx([45.0, 47.0, 49.0], abs=1e-6)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        NaiveForecaster().predict(3)


def test_registry_fresh_instances():
    r1 = default_registry(seasonality=12)
    r2 = default_registry(seasonality=12)
    assert r1["Naive"] is not r2["Naive"]
    assert "SeasonalNaive" in r1  # seasonality > 1
    assert "SeasonalNaive" not in default_registry(seasonality=1)
