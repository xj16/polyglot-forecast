import numpy as np
import pytest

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


def test_load_csv_single_column(tmp_path):
    p = tmp_path / "series.csv"
    p.write_text("value\n10\n11\n12\n13\n")
    s = datasets.load_csv(str(p), seasonality=4)
    assert s.values.tolist() == [10.0, 11.0, 12.0, 13.0]
    assert s.seasonality == 4
    assert s.name == "series"


def test_load_csv_takes_last_column(tmp_path):
    p = tmp_path / "multi.csv"
    p.write_text("date,value\n2020-01,100\n2020-02,120\n2020-03,130\n")
    s = datasets.load_csv(str(p), seasonality=1, name="sales")
    assert s.values.tolist() == [100.0, 120.0, 130.0]
    assert s.name == "sales"


def test_load_csv_empty_raises(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("value\n")
    with pytest.raises(ValueError):
        datasets.load_csv(str(p))
