"""End-to-end benchmark runner and CLI.

Runs the leakage-free rolling-origin backtest for every bundled dataset across
the whole model registry, prints a leaderboard, writes ``results/<name>.csv``
summaries, and (unless ``--no-plot``) renders a Matplotlib comparison figure.

Usage
-----
    python -m polyglot_forecast.benchmark
    python -m polyglot_forecast.benchmark --datasets airline synthetic --horizon 6
    python -m polyglot_forecast.benchmark --no-plot
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np

from . import datasets
from .backtest import BacktestResult, RollingOriginBacktest
from .models import default_registry

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def run_dataset(
    series: datasets.Series,
    horizon: int,
    window: str,
    step: int,
) -> BacktestResult:
    n = series.values.size
    # Choose an initial train size that leaves a healthy number of folds.
    initial = max(2 * series.seasonality, n // 3, 12)
    initial = min(initial, n - horizon - 1)
    initial = max(initial, 2)
    bt = RollingOriginBacktest(
        horizon=horizon,
        initial_train_size=initial,
        step=step,
        window=window,
        window_size=initial if window == "sliding" else None,
    )
    models = default_registry(seasonality=series.seasonality)
    return bt.run(series.values, models)


def _format_table(summary: Dict[str, Dict[str, float]], ranking: List) -> str:
    if not summary:
        return "(no results)"
    metrics = list(next(iter(summary.values())).keys())
    header = f"{'model':<14}" + "".join(f"{m:>10}" for m in metrics)
    lines = [header, "-" * len(header)]
    for name, _ in ranking:
        row = f"{name:<14}" + "".join(f"{summary[name][m]:>10.3f}" for m in metrics)
        lines.append(row)
    return "\n".join(lines)


def save_results(name: str, result: BacktestResult) -> str:
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    path = os.path.join(_RESULTS_DIR, f"{name}.csv")
    summary = result.summary()
    metrics = list(next(iter(summary.values())).keys()) if summary else []
    with open(path, "w", newline="") as fh:
        fh.write("model," + ",".join(metrics) + "\n")
        for model_name, scores in summary.items():
            fh.write(
                model_name
                + ","
                + ",".join(f"{scores[m]:.6f}" for m in metrics)
                + "\n"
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
        ax.barh(models[::-1], scores[::-1], color="#3b7dd8")
        ax.set_title(f"{name} ({metric}, h={result.horizon})")
        ax.set_xlabel(metric)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("polyglot-forecast: rolling-origin backtest leaderboard")
    fig.tight_layout()
    out = os.path.join(_RESULTS_DIR, "leaderboard.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return os.path.normpath(out)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the polyglot-forecast benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=datasets.available(),
        help="dataset names to run (default: all bundled)",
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
    parser.add_argument("--no-plot", action="store_true", help="skip the figure")
    args = parser.parse_args(argv)

    results: Dict[str, BacktestResult] = {}
    for name in args.datasets:
        series = datasets.load(name)
        print(f"\n=== {series.name} :: {series.description}")
        print(f"    n={series.values.size}, seasonality={series.seasonality}")
        result = run_dataset(series, args.horizon, args.window, args.step)
        summary = result.summary()
        ranking = result.ranking(by=args.metric)
        n_folds = len(next(iter(result.per_model_folds.values())))
        print(f"    folds={n_folds}, horizon={args.horizon}, window={args.window}")
        print(_format_table(summary, ranking))
        best = ranking[0][0] if ranking else "n/a"
        print(f"    -> best by {args.metric}: {best}")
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
