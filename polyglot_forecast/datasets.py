"""Bundled, small, open time series for the benchmark.

Two of the series are classic public-domain datasets that ship with the repo as
CSV under ``data/`` (no network access required, ever):

* ``airline``   -- Box & Jenkins monthly international airline passengers
  (1949-1960), the canonical seasonal-with-trend benchmark. Public domain.
* ``sunspots``  -- yearly mean total sunspot number (a decimated slice), a
  long, noisy, quasi-periodic series. Source: SIDC, public domain.

A third series is generated deterministically so the package always has data
even before the CSVs are read, and to give a clean trend+season+noise signal
with a known structure for tests.

All loaders return a plain ``numpy`` float array (values only). A helper also
returns a pandas Series when an index is wanted.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


@dataclass(frozen=True)
class Series:
    """A named time series plus its natural seasonal period."""

    name: str
    values: np.ndarray
    seasonality: int
    description: str

    def as_pandas(self):
        import pandas as pd

        return pd.Series(self.values, name=self.name)


def _read_single_column_csv(path: str) -> np.ndarray:
    values: List[float] = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        # Detect whether the (single) column header is numeric; if so it is data.
        if header is not None and len(header) == 1:
            try:
                values.append(float(header[0]))
            except ValueError:
                pass
        for row in reader:
            if not row:
                continue
            values.append(float(row[-1]))
    return np.asarray(values, dtype=float)


def load_synthetic(n: int = 144, seed: int = 7) -> Series:
    """Deterministic trend + seasonal + AR(1) noise, period 12."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    trend = 10.0 + 0.15 * t
    season = 6.0 * np.sin(2.0 * np.pi * t / 12.0)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0.0, 1.0)
    values = trend + season + noise
    return Series(
        name="synthetic",
        values=values,
        seasonality=12,
        description="Deterministic trend + monthly season + AR(1) noise.",
    )


def load_airline() -> Series:
    path = os.path.join(_DATA_DIR, "airline.csv")
    values = _read_single_column_csv(path)
    return Series(
        name="airline",
        values=values,
        seasonality=12,
        description="Box-Jenkins monthly international airline passengers, 1949-1960.",
    )


def load_sunspots() -> Series:
    path = os.path.join(_DATA_DIR, "sunspots.csv")
    values = _read_single_column_csv(path)
    return Series(
        name="sunspots",
        values=values,
        seasonality=11,
        description="Yearly mean total sunspot number (SIDC), quasi-11-year cycle.",
    )


def load_csv(path: str, seasonality: int = 1, name: str | None = None) -> Series:
    """Load a user-supplied time series from a CSV file (bring-your-own data).

    The file may have one column (values only) or several; the **last** column
    is taken as the series values, matching the bundled-CSV convention. A
    non-numeric header row is skipped automatically. This is what powers
    ``python -m polyglot_forecast.benchmark --csv mydata.csv --seasonality 12``.

    Parameters
    ----------
    path:
        Path to a CSV file with at least one numeric value column.
    seasonality:
        The natural seasonal period of the series (12 for monthly-with-yearly
        season, 4 for quarterly, 1 for none). Used by SeasonalNaive and to
        scale MASE.
    name:
        Display name; defaults to the file's base name.
    """
    values = _read_single_column_csv(path)
    if values.size == 0:
        raise ValueError(f"no numeric values found in {path!r}")
    display = name or os.path.splitext(os.path.basename(path))[0]
    return Series(
        name=display,
        values=values,
        seasonality=max(1, int(seasonality)),
        description=f"User-supplied series from {os.path.basename(path)}.",
    )


_LOADERS = {
    "synthetic": load_synthetic,
    "airline": load_airline,
    "sunspots": load_sunspots,
}


def available() -> List[str]:
    return list(_LOADERS.keys())


def load(name: str) -> Series:
    if name not in _LOADERS:
        raise KeyError(f"unknown dataset {name!r}; choose from {available()}")
    return _LOADERS[name]()


def load_all() -> Dict[str, Series]:
    out: Dict[str, Series] = {}
    for name, loader in _LOADERS.items():
        try:
            out[name] = loader()
        except FileNotFoundError:
            # Bundled CSVs missing (should not happen in a checked-out repo).
            continue
    return out
