# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-07-07

The "make the benchmark trustworthy" release: close the pitch-vs-code gaps,
quantify uncertainty, and ship a live in-browser playground.

### Added

- **MASE wired into the leaderboard.** `mase()` was defined and exported but
  never scored — the backtester's metric dict only held the four scale-dependent
  metrics. MASE is now a first-class scaled metric: the rolling-origin loop
  passes each fold's training slice and the series' seasonality, so every
  leaderboard reports the scale-free, cross-series-comparable error the README
  always advertised.
- **Per-fold dispersion.** `BacktestResult.dispersion(metric)` returns the mean,
  standard deviation, and 25th/75th percentiles of each metric across folds, and
  the CLI now prints an `sd(METRIC)` column plus ±1σ whiskers on the figure — so
  a model's edge is visibly stable or noisy, not an unqualified mean.
- **Significance testing.** `BacktestResult.significance_vs(baseline)`
  paired-bootstraps each model's per-fold loss against a baseline (SeasonalNaive
  by default) and reports a two-sided p-value; the leaderboard marks whether each
  model is *significantly* better than naive at p < 0.05. A distribution-free
  stand-in for Diebold–Mariano appropriate for small, autocorrelated fold counts.
- **Prediction intervals.** `conformal_intervals()` collects leakage-free
  rolling-origin residuals per horizon step and forms split-conformal (quantile)
  bands around a final-fit forecast — no Gaussian assumption. On the airline
  series a nominal 90 % band lands at ~89 % empirical coverage.
- **Interval / quantile metrics.** `pinball_loss`, `coverage`, and the Winkler
  `interval_score` are added and exported.
- **Bring-your-own CSV.** `datasets.load_csv()` and the CLI's
  `--csv PATH --seasonality N` let you point the whole benchmark at your own
  single-column (or last-column) series instead of only the bundled names.
- **`--intervals` / `--alpha` CLI flags** print conformal bands per dataset.
- **In-browser Pyodide demo** (`demo/`): a zero-backend static page that runs the
  real pure-numpy core in the browser, animates the forecast origin walking
  forward, and shows the live leaderboard + significance + a conformal fan band.
  Auto-published to GitHub Pages via `.github/workflows/pages.yml`.
- **Coverage in CI** with `pytest-cov` and an enforced `--cov-fail-under=80`
  floor (currently ~87 %), plus a flagship test module
  (`tests/test_backtest_advanced.py`) covering MASE wiring, dispersion,
  significance, conformal coverage, and the interval metrics.

### Changed

- **Theil–Sen is now fully vectorised** in the library (`np.triu_indices`
  pairwise slopes) instead of a per-row Python loop. The explicit nested-loop
  form is retained in the `parity/` ports as the readable cross-language
  reference, and the parity test still proves the two agree to 1e-9. The O(n²)
  memory/time trade-off is now documented in the module.
- **`RollingOriginBacktest` gained `seasonality` and `scaled_metrics`
  parameters**; NaN folds are ignored when averaging so a degenerate
  seasonal-naive scale can't poison a mean.
- **CI test selection fixed.** The Python job filtered with
  `-k "not (R or Julia or Octave)"`, whose bare `R` matched the letter "r" in
  almost every test id — so only ~6 of 40 tests actually ran. Replaced with a
  precise `polyglot` marker and `-m "not polyglot"`; the Python job now runs the
  full suite (56 cases) on every push. `pip` caching and an apt cache were added
  to speed the four-interpreter parity job.

### Fixed

- Leaderboard means no longer silently drop the one advertised scale-free metric.
- Interval / coverage helpers validate shapes and quantile ranges instead of
  returning garbage.

## [0.1.0] — initial release

- Leakage-free rolling-origin (expanding / sliding) backtester.
- Model zoo: Naive, SeasonalNaive, Drift, TheilSen, ETS, LinReg, RandomForest.
- Point metrics: MAE, RMSE, MAPE, sMAPE (MASE defined but unwired).
- Bundled airline / sunspots / synthetic datasets.
- Theil–Sen robust-trend routine ported to Python, R, Julia and Octave with a
  cross-language parity test.

[0.2.0]: https://github.com/xj16/polyglot-forecast/releases/tag/v0.2.0
[0.1.0]: https://github.com/xj16/polyglot-forecast/releases/tag/v0.1.0
