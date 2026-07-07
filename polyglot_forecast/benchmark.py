"""End-to-end benchmark runner and CLI.

Runs the leakage-free rolling-origin backtest for every requested dataset
across the whole model registry, prints a leaderboard (means, per-fold spread,
and a significance marker versus a naive baseline), writes ``results/<name>.csv``
summaries, and (unless ``--no-plot``) renders a Matplotlib comparison figure.

Usage
-----
    python -m polyglot_forecast.benchmark
    python -m polyglot_forecast.benchmark --datasets airline synthetic --horizon 6
    python -m polyglot_forecast.benchmark --csv my_series.csv --seasonality 12
    python -m polyglot_forecast.benchmark --intervals --no-plot
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional

from . import datasets
from .backtest import BacktestResult, RollingOriginBacktest, conformal_intervals
from .models import default_registry

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# The baseline every model's significance is measured against. Falls back to
# "Naive" when a dataset has no seasonality (SeasonalNaive is absent).
_BASELINE_PREFERENCE = ("SeasonalNaive", "Naive", "Drift")


def _pick_initial(n: int, seasonality: int, horizon: int) -> int:
    initial = max(2 * seasonality, n // 3, 12)
    initial = min(initial, n - horizon - 1)
    initial = max(initial, 2)
    return initial


def run_dataset(
    series: datasets.Series,
    horizon: int,
    window: str,
    step: int,
) -> BacktestResult:
    n = series.values.size
    initial = _pick_initial(n, series.seasonality, horizon)
    bt = RollingOriginBacktest(
        horizon=horizon,
        initial_train_size=initial,
        step=step,
        window=window,
        window_size=initial if window == "sliding" else None,
        seasonality=series.seasonality,
    )
    models = default_registry(seasonality=series.seasonality)
    return bt.run(series.values, models)


def _pick_baseline(result: BacktestResult) -> Optional[str]:
    for candidate in _BASELINE_PREFERENCE:
        if candidate in result.per_model_folds:
            return candidate
    return None


def _format_table(result: BacktestResult, ranking: List, metric: str) -> str:
    summary = result.summary()
    if not summary:
        return "(no results)"
    metrics = list(next(iter(summary.values())).keys())
    disp = result.dispersion(metric)
    baseline = _pick_baseline(result)
    sig = result.significance_vs(baseline, metric=metric) if baseline else {}

    header = (
        f"{'model':<14}"
        + "".join(f"{m:>10}" for m in metrics)
        + f"{'sd(' + metric + ')':>14}"
        + f"{'  vs ' + (baseline or 'n/a'):>18}"
    )
    lines = [header, "-" * len(header)]
    for name, _ in ranking:
        row = f"{name:<14}" + "".join(f"{summary[name][m]:>10.3f}" for m in metrics)
        std = disp.get(name, {}).get("std", float("nan"))
        row += f"{std:>14.3f}"
        if name == baseline:
            marker = "(baseline)"
        elif name in sig:
            s = sig[name]
            arrow = "better" if s["mean_diff"] < 0 else "worse"
            star = "*" if s["p_value"] < 0.05 else ""
            marker = f"{arrow} p={s['p_value']:.3f}{star}"
        else:
            marker = ""
        row += f"{marker:>18}"
        lines.append(row)
    lines.append("")
    lines.append("  * = significant at p<0.05 (paired bootstrap over folds);"
                 " lower is better for every metric.")
    return "\n".join(lines)


def save_results(name: str, result: BacktestResult) -> str:
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    path = os.path.join(_RESULTS_DIR, f"{name}.csv")
    summary = result.summary()
    metrics = list(next(iter(summary.values())).keys()) if summary else []
    disp = result.dispersion(metrics[0]) if metrics else {}
    std_header = f",{metrics[0]}_std,folds" if metrics else ",std,folds"
    with open(path, "w", newline="") as fh:
        fh.write("model," + ",".join(metrics) + std_header + "\n")
        for model_name, scores in summary.items():
            d = disp.get(model_name, {})
            fh.write(
                model_name
                + ","
                + ",".join(f"{scores[m]:.6f}" for m in metrics)
                + f",{d.get('std', float('nan')):.6f},{d.get('n', 0)}\n"
            )
    return os.path.normpath(path)


def plot_results(results: Dict[str, BacktestResult], metric: str = "MAE") -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    os.makedirs(_RESULTS_DIR, exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for ax, (name, result) in zip(axes[0], results.items()):
        ranking = result.ranking(by=metric)
        models = [m for m, _ in ranking]
        scores = [s for _, s in ranking]
        disp = result.dispersion(metric)
        errs = [disp.get(m, {}).get("std", 0.0) for m in models]
        ax.barh(
            models[::-1],
            scores[::-1],
            xerr=errs[::-1],
            color="#3b7dd8",
            error_kw={"ecolor": "#1b3a66", "alpha": 0.6},
        )
        ax.set_title(f"{name} ({metric}, h={result.horizon})")
        ax.set_xlabel(f"{metric}  (bars = mean, whiskers = ±1 std across folds)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("polyglot-forecast: rolling-origin backtest leaderboard")
    fig.tight_layout()
    out = os.path.join(_RESULTS_DIR, "leaderboard.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return os.path.normpath(out)


def _print_intervals(series: datasets.Series, horizon: int, alpha: float) -> None:
    """Print a conformal prediction interval for a couple of models."""
    from .models import DriftForecaster, TheilSenForecaster

    n = series.values.size
    initial = _pick_initial(n, series.seasonality, horizon)
    nominal = int(round((1.0 - alpha) * 100))
    print(f"    conformal {nominal}% prediction intervals (h={horizon}):")
    for label, model in (("Drift", DriftForecaster()), ("TheilSen", TheilSenForecaster())):
        try:
            point, lower, upper, cover = conformal_intervals(
                series.values,
                model,
                horizon=horizon,
                initial_train_size=initial,
                alpha=alpha,
            )
        except ValueError as exc:
            print(f"      {label}: {exc}")
            continue
        avg_cover = float(cover.mean())
        print(
            f"      {label:<9} step1 = {point[0]:.2f} "
            f"[{lower[0]:.2f}, {upper[0]:.2f}]  "
            f"empirical coverage ~ {avg_cover * 100:.0f}% (nominal {nominal}%)"
        )


def _load_requested(args) -> List[datasets.Series]:
    if args.csv:
        return [datasets.load_csv(args.csv, seasonality=args.seasonality)]
    return [datasets.load(name) for name in args.datasets]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the polyglot-forecast benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=datasets.available(),
        help="bundled dataset names to run (default: all bundled)",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="path to your own CSV (last column = values); overrides --datasets",
    )
    parser.add_argument(
        "--seasonality",
        type=int,
        default=1,
        help="seasonal period for a --csv series (12 monthly, 4 quarterly, 1 none)",
    )
    parser.add_argument("--horizon", type=int, default=6, help="forecast horizon")
    parser.add_argument("--step", type=int, default=1, help="rolling-origin step")
    parser.add_argument(
        "--window",
        choices=["expanding", "sliding"],
        default="expanding",
        help="training window mode",
    )
    parser.add_argument("--metric", default="MAE", help="metric to rank/plot by")
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="also print conformal prediction intervals per dataset",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="miscoverage for intervals (0.1 -> 90%% interval)",
    )
    parser.add_argument("--no-plot", action="store_true", help="skip the figure")
    args = parser.parse_args(argv)

    results: Dict[str, BacktestResult] = {}
    for series in _load_requested(args):
        name = series.name
        print(f"\n=== {series.name} :: {series.description}")
        print(f"    n={series.values.size}, seasonality={series.seasonality}")
        result = run_dataset(series, args.horizon, args.window, args.step)
        ranking = result.ranking(by=args.metric)
        n_folds = len(next(iter(result.per_model_folds.values())))
        print(f"    folds={n_folds}, horizon={args.horizon}, window={args.window}")
        print(_format_table(result, ranking, args.metric))
        best = ranking[0][0] if ranking else "n/a"
        print(f"    -> best by {args.metric}: {best}")
        if args.intervals:
            _print_intervals(series, args.horizon, args.alpha)
        csv_path = save_results(name, result)
        print(f"    wrote {csv_path}")
        results[name] = result

    if not args.no_plot and results:
        fig_path = plot_results(results, metric=args.metric)
        if fig_path:
            print(f"\nwrote figure {fig_path}")
        else:
            print("\n(matplotlib unavailable; skipped figure)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
