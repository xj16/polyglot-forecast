"""Cross-language parity test for the Theil-Sen reference routine.

The Python library implementation, the standalone Python port, and whichever of
R / Julia / Octave are installed on the machine are all run on the same fixture.
Every available port must agree with the library result to a tight tolerance.

Ports whose interpreter is not installed are skipped (not failed) locally; the
CI workflow installs all four so the full matrix is exercised on GitHub.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from polyglot_forecast.theilsen import theil_sen

_HERE = os.path.dirname(__file__)
_PARITY = os.path.normpath(os.path.join(_HERE, "..", "parity"))
_FIXTURE = os.path.join(_PARITY, "fixture.csv")

TOL = 1e-9


def _load_fixture():
    x, y = [], []
    with open(_FIXTURE, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            x.append(float(row[0]))
            y.append(float(row[1]))
    return np.asarray(x), np.asarray(y)


def _reference():
    x, y = _load_fixture()
    line = theil_sen(x, y)
    return line.slope, line.intercept


def _parse_output(text: str):
    parts = text.strip().split()
    assert len(parts) == 2, f"expected 'slope intercept', got: {text!r}"
    return float(parts[0]), float(parts[1])


def _run(cmd):
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc.stdout


def test_reference_matches_library():
    slope, intercept = _reference()
    # Sanity: the fixture is a near-perfect slope-2 line with one outlier;
    # Theil-Sen should recover slope ~2.
    assert slope == pytest.approx(2.0, abs=0.2)


def test_python_port_parity():
    ref_slope, ref_intercept = _reference()
    script = os.path.join(_PARITY, "python", "theil_sen.py")
    out = _run([sys.executable, script, _FIXTURE])
    slope, intercept = _parse_output(out)
    assert slope == pytest.approx(ref_slope, abs=TOL)
    assert intercept == pytest.approx(ref_intercept, abs=TOL)


@pytest.mark.polyglot
@pytest.mark.parametrize(
    "exe,args,script",
    [
        ("Rscript", [], os.path.join(_PARITY, "r", "theil_sen.R")),
        ("julia", [], os.path.join(_PARITY, "julia", "theil_sen.jl")),
        ("octave", ["--quiet", "--norc"], os.path.join(_PARITY, "octave", "theil_sen.m")),
    ],
    ids=["R", "Julia", "Octave"],
)
def test_language_port_parity(exe, args, script):
    if shutil.which(exe) is None:
        pytest.skip(f"{exe} not installed on this machine")
    ref_slope, ref_intercept = _reference()
    out = _run([exe, *args, script, _FIXTURE])
    slope, intercept = _parse_output(out)
    assert slope == pytest.approx(ref_slope, abs=TOL)
    assert intercept == pytest.approx(ref_intercept, abs=TOL)
