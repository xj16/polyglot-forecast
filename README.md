# polyglot-forecast

**A time-series forecasting benchmark you can actually trust** — leakage-free
rolling-origin evaluation, uncertainty you can measure (prediction intervals +
significance tests, not just unqualified means), and one robust statistical
routine implemented *identically* in **Python, R, Julia and Octave/MATLAB** with
an automated cross-language parity test.

[![CI](https://github.com/xj16/polyglot-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/xj16/polyglot-forecast/actions/workflows/ci.yml)
[![Pages](https://github.com/xj16/polyglot-forecast/actions/workflows/pages.yml/badge.svg)](https://github.com/xj16/polyglot-forecast/actions/workflows/pages.yml)
![coverage ≥80% (gated)](https://img.shields.io/badge/coverage-%E2%89%A580%25%20(CI--gated)-brightgreen)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **▶ [Live in-browser demo](https://xj16.github.io/polyglot-forecast/)** — pick a
> dataset, horizon and window, hit *Run*, and *watch the forecast origin walk
> forward*. Runs the real forecasting core under Pyodide; no server, no install.

---

## What it is

`polyglot-forecast` is two things in one small, honest repository:

1. **A forecasting benchmark you can trust.** It backtests forecasters with a
   *leakage-free rolling-origin* protocol — every model is scored only on data it
   could not have seen at forecast time — and it reports its results **with
   uncertainty**: per-fold spread, a significance test against the naive
   baseline, and split-conformal prediction intervals. No accidental peeking at
   the future, and no "LinReg beats RandomForest" claims that are really within
   noise.

2. **A polyglot parity demonstration.** The core statistical routine — the
   **Theil–Sen** robust trend estimator — is re-implemented in **Python, R,
   Julia and Octave** (the Octave version is written in the common MATLAB/Octave
   subset, so it runs unmodified under MATLAB too). A test feeds all of them the
   same data and asserts the outputs agree to `1e-9`.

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
  windows — and this repo reports the *variance* of that average, not just its
  mean, plus a bootstrap p-value so a small edge over naive is qualified.
- **No uncertainty.** A point forecast with no interval and no significance test
  is a number pretending to be a conclusion. Conformal intervals and a
  paired-bootstrap test are built in.
- **Cross-language drift.** "The R version gives a slightly different number" is
  a classic silent bug. Pinning one routine across four languages with an exact
  parity test makes any divergence a failing test, not a shrug.

## Features

- **Leakage-free rolling-origin backtesting** — expanding *or* sliding windows,
  configurable horizon and step; the origin walks forward across the series.
- **Uncertainty, not just means**:
  - **MASE** — the scale-free, cross-series-comparable metric — is scored on
    every fold (a `<1` MASE beats the seasonal-naive baseline).
  - **Per-fold dispersion** (std + IQR) reported for every metric.
  - **Significance test** — a paired bootstrap of each model's per-fold loss vs
    the naive baseline, with a "significantly better than naive?" p-value.
  - **Split-conformal prediction intervals** + `coverage`, `pinball_loss` and the
    Winkler `interval_score` metrics.
- **A model zoo behind one `fit`/`predict` API**:
  - `Naive`, `SeasonalNaive`, `Drift` — classical baselines
  - `TheilSen` — robust-trend forecaster (the polyglot routine, extrapolated)
  - `ETS` — Holt/Holt-Winters via statsmodels, with a pure-numpy SES fallback
  - `LinReg`, `RandomForest` — autoregressive ML on lagged features (scikit-learn)
- **Bring your own data** — point the CLI at any CSV (`--csv mine.csv
  --seasonality 12`), not just the bundled names.
- **Bundled open datasets** (no network, ever): Box–Jenkins airline passengers,
  yearly sunspot numbers (SIDC), and a deterministic synthetic trend+season.
- **The polyglot Theil–Sen routine** in `parity/{python,r,julia,octave}` with a
  cross-language parity test and a CI job that installs all four interpreters.
- **A live in-browser demo** (Pyodide) that animates the whole thing.
- **CLI** that runs the whole benchmark, writes CSV leaderboards and a
  Matplotlib figure (with error bars).

## Leaderboard (example run)

`python -m polyglot_forecast.benchmark --horizon 6` produces per-dataset
leaderboards like:

```
=== airline :: Box-Jenkins monthly international airline passengers, 1949-1960.
    folds=91, horizon=6, window=expanding
model                MAE      RMSE      MAPE     sMAPE      MASE       sd(MAE)  vs SeasonalNaive
------------------------------------------------------------------------------------------------
LinReg            18.939    21.231     6.138     6.028     0.701         8.380   better p=0.000*
RandomForest      28.567    33.551     8.469     8.522     1.044         9.642   better p=0.001*
SeasonalNaive     35.322    37.142    10.356    11.057     1.296        14.975        (baseline)
TheilSen          43.847    53.985    12.010    12.630     1.580        24.008    worse p=0.000*
Drift             60.261    69.001    17.551    17.140     2.169        32.195    worse p=0.000*
    -> best by MAE: LinReg

  * = significant at p<0.05 (paired bootstrap over folds); lower is better.
```

Note the extra columns beyond raw error: **MASE** (LinReg's 0.701 means it beats
the seasonal-naive baseline; TheilSen's 1.58 means it loses to it), **sd(MAE)**
(the per-fold spread), and a **significance marker**. The figure at
`results/leaderboard.png` carries ±1σ whiskers:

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

# Add conformal prediction intervals to the report
python -m polyglot_forecast.benchmark --horizon 6 --intervals

# Point it at your own CSV (last column = values)
python -m polyglot_forecast.benchmark --csv my_series.csv --seasonality 12

# Pick datasets / windows
python -m polyglot_forecast.benchmark --datasets airline synthetic --window sliding --horizon 12

# Run the test suite (unit + leakage + parity) with coverage
pip install pytest pytest-cov
pytest -m "not polyglot" --cov=polyglot_forecast --cov-report=term-missing
```

### Library usage

```python
from polyglot_forecast import RollingOriginBacktest, conformal_intervals, datasets
from polyglot_forecast.models import default_registry, DriftForecaster

series = datasets.load("airline")
backtest = RollingOriginBacktest(horizon=6, initial_train_size=36, step=3,
                                 window="expanding", seasonality=series.seasonality)
result = backtest.run(series.values, default_registry(seasonality=series.seasonality))

print(result.to_frame())                 # pandas summary, rows = models
print(result.ranking(by="MASE"))         # [('LinReg', 0.70), ('RandomForest', 1.04), ...]
print(result.dispersion("MAE"))          # per-model mean / std / IQR across folds
print(result.significance_vs("SeasonalNaive"))   # bootstrap p-values vs naive

# 90% split-conformal prediction interval for one model
point, lower, upper, coverage = conformal_intervals(
    series.values, DriftForecaster(), horizon=6, initial_train_size=36, alpha=0.1)
```

See [`examples/quickstart.py`](examples/quickstart.py).

## Architecture

```
                     ┌─────────────────────────────────────────────┐
   your data / CSV ──▶  datasets.load / load_csv  →  numpy series   │
                     └───────────────────────┬─────────────────────┘
                                             ▼
        ┌───────────────  RollingOriginBacktest  ───────────────┐
        │  owns the split → each fold hands the model ONLY       │
        │  y[:origin]; scores against y[origin:origin+h].        │
        │  (leakage impossible by construction)                  │
        └───────┬───────────────────────────────────┬───────────┘
                ▼                                     ▼
      models/*  fit/predict                   metrics.py
      Naive · Drift · SeasonalNaive           MAE · RMSE · MAPE · sMAPE
      TheilSen · ETS · LinReg · RF            · MASE (scaled per-fold)
                │                              · pinball / coverage / interval
                ▼                                     │
      BacktestResult  ──────────────────────────────┘
        summary() · dispersion() · significance_vs() · conformal_intervals()
                │
                ├─▶ benchmark.py  → console leaderboard + results/*.csv + figure
                └─▶ demo/         → same core under Pyodide, live in the browser

  parity/{python,r,julia,octave}/theil_sen  ── one routine, four languages,
                                                diffed to 1e-9 by test_parity.py
```

The whole design turns on one idea: **the backtester constructs the training
slice and hands the model only that slice**, so no model can see the future.
Every layer above (metrics, intervals, significance) rides on that leakage-free
residual stream.

## The polyglot routine: Theil–Sen

Theil–Sen estimates a line `y = slope·x + intercept` where `slope` is the
**median of all pairwise slopes** and `intercept` is the median of the residual
offsets. It has a ~29 % breakdown point — a handful of gross outliers barely move
it — and it is fully deterministic, which makes an *exact* cross-language parity
check meaningful (no RNG, no optimiser tolerances to hand-wave away).

The library implementation is **vectorised** (`np.triu_indices` over all `i<j`
pairs, O(n²) memory/time — exact Theil-Sen is inherently all-pairs); the `parity/`
ports keep the explicit nested loop as the readable cross-language reference, and
the parity test proves the two forms agree. Every port reads a two-column CSV and
prints `<slope> <intercept>`:

```bash
python parity/python/theil_sen.py parity/fixture.csv      # -> 2 2.1
Rscript parity/r/theil_sen.R        parity/fixture.csv     # -> 2 2.1
julia   parity/julia/theil_sen.jl   parity/fixture.csv     # -> 2 2.1
octave --quiet --norc parity/octave/theil_sen.m parity/fixture.csv   # -> 2 2.1
```

`tests/test_parity.py` runs the library implementation, the standalone Python
port, and whichever of R/Julia/Octave are installed, and asserts they all agree
to `1e-9`. The `parity` CI job installs **all four**. (Locally, missing
interpreters are *skipped*, not failed; they carry the `polyglot` pytest marker.)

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
future values — impossible if any future point had leaked. The
[live demo](https://xj16.github.io/polyglot-forecast/) animates exactly this.

## Project layout

```
polyglot_forecast/        # Python flagship package
  backtest.py             #   leakage-free engine + dispersion + significance + conformal
  metrics.py              #   MAE / RMSE / MAPE / sMAPE / MASE + interval metrics
  theilsen.py             #   vectorised reference Theil-Sen (the polyglot routine)
  datasets.py             #   bundled open series + bring-your-own CSV loader
  benchmark.py            #   CLI: run everything, write CSV + figure
  models/                 #   Naive, Drift, SeasonalNaive, TheilSen, ETS, ML
parity/
  python|r|julia|octave/  #   the same routine in four languages
  fixture.csv             #   shared parity input
demo/                     #   in-browser Pyodide playground (core.py + index.html)
data/                     #   airline.csv, sunspots.csv (public domain)
tests/                    #   unit + leakage + advanced + cross-language parity
examples/quickstart.py
.github/workflows/        #   ci.yml (Python matrix + 4-language parity), pages.yml
```

## Tech stack

**Python** (numpy, pandas, scikit-learn, statsmodels, matplotlib) · **R** ·
**Julia** · **Octave / MATLAB-compatible** · **Pyodide/WebAssembly** (demo) ·
**GitHub Actions**.

## Datasets & licensing

- **airline** — Box & Jenkins international airline passengers (1949–1960), a
  public-domain teaching dataset.
- **sunspots** — yearly mean total sunspot number, sourced from SIDC (Royal
  Observatory of Belgium), released for free use.
- **synthetic** — generated deterministically inside the package.

Code is MIT licensed — see [LICENSE](LICENSE). Release notes in
[CHANGELOG.md](CHANGELOG.md).
