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

The library implementation here is **fully vectorised**: it forms every
pairwise slope at once with an upper-triangular index (``np.triu_indices``)
rather than a Python loop, so it is fast for the bundled series. This is
``O(n^2)`` in both time and memory -- unavoidable for exact Theil-Sen, which is
defined over all ``n(n-1)/2`` pairs. For the ~144-point benchmark series that
is a few thousand slopes and instant; past a few thousand points you would
switch to a *subsampled* Theil-Sen (a random sample of pairs), trading the
exactness for linear memory. The readable, explicit nested-loop form that the
R / Julia / Octave parity ports use lives in ``parity/`` -- keeping the loop
there (where it reads clearly) and the vectorised form here (where it runs
fast) is a deliberate readability-vs-speed split, and the parity test proves
the two forms agree to 1e-9.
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

    # All pairwise slopes for i < j, vectorised via the upper-triangular index.
    # This forms the same set of slopes the explicit ``for i: for j>i`` loop in
    # the parity ports produces, but in one broadcast -- O(n^2) memory, no
    # Python-level loop. triu_indices(n, k=1) enumerates exactly the i<j pairs.
    ii, jj = np.triu_indices(n, k=1)
    dx = x_arr[jj] - x_arr[ii]
    dy = y_arr[jj] - y_arr[ii]
    mask = dx != 0.0
    if not np.any(mask):
        raise ValueError("need at least two distinct x values")

    all_slopes = dy[mask] / dx[mask]
    slope = _median(all_slopes)
    intercept = _median(y_arr - slope * x_arr)
    return TheilSenLine(slope=float(slope), intercept=float(intercept))
