# polyglot-forecast

**Time-series forecasting benchmark across Python, R & Julia** — with a
leakage-free rolling-origin backtester, classical + ML models compared on
bundled open series, and one robust statistical routine implemented *identically*
in **Python, R, Julia and Octave/MATLAB** with an automated parity test.

[![CI](https://github.com/xj16/polyglot-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/xj16/polyglot-forecast/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## What it is

`polyglot-forecast` is two things in one small, honest repository:

1. **A forecasting benchmark you can trust.** It backtests forecasters with a
   *leakage-free rolling-origin* protocol — every model is scored only on data
   it could not have seen at forecast time. No accidental peeking at the future,
   which is the single most common way forecasting benchmarks lie to you.

2. **A polyglot parity demonstration.** The core statistical routine — the
   **Theil–Sen** robust trend estimator — is re-implemented line-for-line in
   **Python, R, Julia and Octave** (the Octave version is written in the common
   MATLAB/Octave subset, so it runs unmodified under MATLAB too). A test feeds
   all of them the same data and asserts the outputs agree to `1e-9`.

Python is the runnable flagship (statsmodels / scikit-learn / pandas / numpy /
matplotlib). R, Julia and Octave ship as scripts and are exercised in CI.

## Why

Forecasting comparisons are easy to get subtly wrong:

- **Leakage.** Fitting a scaler, imputer, or model on the whole series before
  "backtesting" inflates every score. Here the backtester *owns* the split, so a
  model physically cannot receive future data — the `test_backtest.py` leakage
  test proves it.
- **Single-split luck.** One train/test split rewards models that happened to
  suit that split. Rolling-origin evaluation averages over many out-of-sample
  windows.
- **Cross-language drift.** "The R version gives a slightly different number"
  is a classic silent bug. Pinning one routine across four languages with an
  exact parity test makes any divergence a failing test, not a shrug.

## Features

- **Leakage-free rolling-origin backtesting** — expanding *or* sliding windows,
  configurable horizon and step; the origin walks forward across the series.
- **A model zoo behind one `fit`/`predict` API**:
  - `Naive`, `SeasonalNaive`, `Drift` — classical baselines
  - `TheilSen` — robust-trend forecaster (the polyglot routine, extrapolated)
  - `ETS` — Holt/Holt-Winters via statsmodels, with a pure-numpy SES fallback
  - `LinReg`, `RandomForest` — autoregressive ML on lagged features (scikit-learn)
- **Standard metrics**: MAE, RMSE, MAPE, sMAPE, MASE.
- **Bundled open datasets** (no network, ever): Box–Jenkins airline passengers,
  yearly sunspot numbers (SIDC), and a deterministic synthetic trend+season.
- **The polyglot Theil–Sen routine** in `parity/{python,r,julia,octave}` with a
  cross-language parity test and a CI job that installs all four interpreters.
- **CLI** that runs the whole benchmark, writes CSV leaderboards and a
  Matplotlib figure.

## Leaderboard (example run)

`python -m polyglot_forecast.benchmark --horizon 6` produces per-dataset
leaderboards like:

```
=== airline :: Box-Jenkins monthly international airline passengers, 1949-1960.
    folds=91, horizon=6, window=expanding
model                MAE      RMSE      MAPE     sMAPE
------------------------------------------------------
LinReg            18.939    21.231     6.138     6.028
RandomForest      28.567    33.551     8.469     8.522
SeasonalNaive     35.322    37.142    10.356    11.057
TheilSen          43.847    53.985    12.010    12.630
...
    -> best by MAE: LinReg
```

…and a figure at `results/leaderboard.png`:

![leaderboard](docs/leaderboard.png)

## Install & run

Requires Python 3.9+ (CI runs 3.11 / 3.12). From a checkout:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix:     source .venv/bin/activate
pip install -r requirements.txt

# Run the whole benchmark (writes results/*.csv and results/leaderboard.png)
python -m polyglot_forecast.benchmark --horizon 6

# Pick datasets / windows
python -m polyglot_forecast.benchmark --datasets airline synthetic --window sliding --horizon 12

# Run the test suite (unit + leakage + parity)
pip install pytest && pytest -q
```

### Library usage

```python
from polyglot_forecast import RollingOriginBacktest, datasets
from polyglot_forecast.models import default_registry

series = datasets.load("airline")
backtest = RollingOriginBacktest(horizon=6, initial_train_size=36,
                                 step=3, window="expanding")
result = backtest.run(series.values, default_registry(seasonality=series.seasonality))

print(result.to_frame())            # pandas summary, rows = models
print(result.ranking(by="MAE"))     # [('LinReg', 18.2), ('RandomForest', 26.1), ...]
```

See [`examples/quickstart.py`](examples/quickstart.py).

## The polyglot routine: Theil–Sen

Theil–Sen estimates a line `y = slope·x + intercept` where `slope` is the
**median of all pairwise slopes** and `intercept` is the median of the residual
offsets. It has a ~29% breakdown point — a handful of gross outliers barely move
it — and it is fully deterministic, which makes an *exact* cross-language parity
check meaningful (no RNG, no optimiser tolerances to hand-wave away).

Every port reads a two-column CSV and prints `<slope> <intercept>`:

```bash
python parity/python/theil_sen.py parity/fixture.csv      # -> 2 2.1
Rscript parity/r/theil_sen.R        parity/fixture.csv     # -> 2 2.1
julia   parity/julia/theil_sen.jl   parity/fixture.csv     # -> 2 2.1
octave --quiet --norc parity/octave/theil_sen.m parity/fixture.csv   # -> 2 2.1
```

`tests/test_parity.py` runs the library implementation, the standalone Python
port, and whichever of R/Julia/Octave are installed, and asserts they all agree
to `1e-9`. The `parity` CI job installs **all four** so the full matrix runs on
every push. (Locally, missing interpreters are *skipped*, not failed.)

## How leakage-free backtesting works

For a series of length `n`, horizon `h`, and initial train size `t₀`:

```
origin = t0, t0+step, t0+2·step, …   (while origin + h ≤ n)
  train on  y[:origin]        (expanding)   or  y[origin-w:origin]  (sliding)
  forecast  h steps
  score against  y[origin : origin+h]
```

Because the backtester constructs the training slice itself and hands the model
*only* that slice, a model cannot see `y[origin:]`. The test
`test_backtest.py::test_no_future_leakage` verifies this on a monotonic series:
every forecast equals the last training value and is strictly below the true
future values — impossible if any future point had leaked.

## Project layout

```
polyglot_forecast/        # Python flagship package
  backtest.py             #   leakage-free rolling-origin engine
  metrics.py              #   MAE / RMSE / MAPE / sMAPE / MASE
  theilsen.py             #   reference Theil-Sen (the polyglot routine)
  datasets.py             #   bundled open series loaders
  benchmark.py            #   CLI: run everything, write CSV + figure
  models/                 #   Naive, Drift, SeasonalNaive, TheilSen, ETS, ML
parity/
  python|r|julia|octave/  #   the same routine in four languages
  fixture.csv             #   shared parity input
data/                     #   airline.csv, sunspots.csv (public domain)
tests/                    #   unit + leakage + cross-language parity
examples/quickstart.py
.github/workflows/ci.yml  #   Python matrix + 4-language parity job
```

## Tech stack

**Python** (numpy, pandas, scikit-learn, statsmodels, matplotlib) · **R** ·
**Julia** · **Octave / MATLAB-compatible** · **GitHub Actions**.

## Datasets & licensing

- **airline** — Box & Jenkins international airline passengers (1949–1960), a
  public-domain teaching dataset.
- **sunspots** — yearly mean total sunspot number, sourced from SIDC (Royal
  Observatory of Belgium), released for free use.
- **synthetic** — generated deterministically inside the package.

Code is MIT licensed — see [LICENSE](LICENSE).
