"""Minimal library usage example.

Run:  python examples/quickstart.py
"""

import os
import sys

# Allow running from a fresh checkout without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from polyglot_forecast import RollingOriginBacktest
from polyglot_forecast import datasets
from polyglot_forecast.models import default_registry


def main() -> None:
    series = datasets.load("airline")
    print(f"Dataset: {series.name} (n={series.values.size}, "
          f"seasonality={series.seasonality})")

    backtest = RollingOriginBacktest(
        horizon=6,
        initial_train_size=36,
        step=3,
        window="expanding",
    )
    models = default_registry(seasonality=series.seasonality)
    result = backtest.run(series.values, models)

    print("\nMean error across rolling-origin folds:")
    for name, mae in result.ranking(by="MAE"):
        print(f"  {name:<14} MAE={mae:8.3f}")

    best = result.ranking(by="MAE")[0][0]
    print(f"\nBest model by MAE: {best}")


if __name__ == "__main__":
    main()
