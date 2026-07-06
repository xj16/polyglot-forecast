import numpy as np

from polyglot_forecast import datasets


def test_available():
    assert set(datasets.available()) == {"synthetic", "airline", "sunspots"}


def test_load_airline():
    s = datasets.load("airline")
    assert s.values.size == 144  # 12 years x 12 months
    assert s.seasonality == 12
    assert np.all(np.isfinite(s.values))
    assert s.values[0] == 112.0  # first Box-Jenkins value


def test_load_sunspots():
    s = datasets.load("sunspots")
    assert s.values.size > 100
    assert s.seasonality == 11
    assert np.all(np.isfinite(s.values))


def test_synthetic_deterministic():
    a = datasets.load_synthetic(seed=7).values
    b = datasets.load_synthetic(seed=7).values
    assert np.array_equal(a, b)


def test_load_all():
    out = datasets.load_all()
    assert "airline" in out and "synthetic" in out and "sunspots" in out
