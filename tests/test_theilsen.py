import numpy as np
import pytest

from polyglot_forecast.theilsen import theil_sen, TheilSenLine, _median


def test_median_odd_even():
    assert _median([3, 1, 2]) == 2.0
    assert _median([4, 1, 3, 2]) == 2.5


def test_perfect_line_recovered():
    x = np.arange(10, dtype=float)
    y = 2.5 * x + 1.0
    line = theil_sen(x, y)
    assert line.slope == pytest.approx(2.5, abs=1e-9)
    assert line.intercept == pytest.approx(1.0, abs=1e-9)


def test_robust_to_single_outlier():
    x = np.arange(11, dtype=float)
    y = 3.0 * x + 2.0
    y[5] += 1000.0  # gross outlier
    line = theil_sen(x, y)
    # Theil-Sen should barely move despite the huge outlier.
    assert line.slope == pytest.approx(3.0, abs=1e-6)
    assert line.intercept == pytest.approx(2.0, abs=1.0)


def test_predict_vectorized():
    line = TheilSenLine(slope=2.0, intercept=1.0)
    out = line.predict([0.0, 1.0, 2.0])
    assert list(out) == [1.0, 3.0, 5.0]


def test_errors():
    with pytest.raises(ValueError):
        theil_sen([1.0], [1.0])
    with pytest.raises(ValueError):
        theil_sen([1.0, 1.0], [2.0, 3.0])  # no distinct x
    with pytest.raises(ValueError):
        theil_sen([1.0, 2.0], [1.0])  # length mismatch
