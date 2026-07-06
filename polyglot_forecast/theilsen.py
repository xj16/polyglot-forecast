"""Theil-Sen robust linear trend estimator -- the polyglot reference routine.

This is the single numerical routine that is re-implemented **byte-for-byte
identically** in Python, R, Julia and Octave/MATLAB under ``parity/``. A parity
test (``tests/test_parity.py``) runs every available language on the same input
and asserts the slope/intercept agree to a tight tolerance.

Why Theil-Sen?

* It is a genuinely useful, robust trend estimator (breakdown point ~29.3%),
  far less sensitive to outliers than ordinary least squares.
* The algorithm is fully deterministic -- the median of all pairwise slopes --
  so an exact cross-language parity check is meaningful (no RNG, no threading
  nondeterminism, no optimiser tolerance to explain away disagreement).
* It doubles as a baseline forecaster: extrapolating the robust line gives the
  ``TheilSenForecaster`` used in the benchmark.

The implementation deliberately avoids SciPy so that the Python version mirrors
the plain-array logic used in the other three languages line for line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TheilSenLine:
    """A fitted robust line ``y = slope * x + intercept``."""

    slope: float
    intercept: float

    def predict(self, x):
        """Evaluate the fitted line at ``x`` (scalar or array-like)."""
        x_arr = np.asarray(x, dtype=float)
        return self.slope * x_arr + self.intercept


def _median(values: np.ndarray) -> float:
    """Median with the exact averaging convention shared by all four ports.

    We sort and index rather than call ``np.median`` so the tie-breaking /
    even-length averaging rule is transparent and matches the R/Julia/Octave
    ports exactly.
    """
    s = np.sort(np.asarray(values, dtype=float))
    n = s.size
    if n == 0:
        raise ValueError("median of empty sequence")
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return float(0.5 * (s[mid - 1] + s[mid]))


def theil_sen(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> TheilSenLine:
    """Fit a Theil-Sen robust line to paired samples ``(x, y)``.

    The slope is the median of the pairwise slopes
    ``(y_j - y_i) / (x_j - x_i)`` over all ``i < j`` with ``x_i != x_j``.
    The intercept is the median of ``y_k - slope * x_k``.

    Parameters
    ----------
    x, y:
        Equal-length sequences of finite floats. At least two distinct ``x``
        values are required.

    Returns
    -------
    TheilSenLine
        The fitted slope and intercept.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length")
    n = x_arr.size
    if n < 2:
        raise ValueError("need at least two points")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must be finite")

    # All pairwise slopes for i < j where x differs.
    slopes = []
    for i in range(n - 1):
        dx = x_arr[i + 1 :] - x_arr[i]
        dy = y_arr[i + 1 :] - y_arr[i]
        mask = dx != 0.0
        if np.any(mask):
            slopes.append(dy[mask] / dx[mask])

    if not slopes:
        raise ValueError("need at least two distinct x values")

    all_slopes = np.concatenate(slopes)
    slope = _median(all_slopes)
    intercept = _median(y_arr - slope * x_arr)
    return TheilSenLine(slope=float(slope), intercept=float(intercept))
