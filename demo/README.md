# polyglot-forecast — in-browser demo

A **zero-backend** static page that runs the real forecasting core under
[Pyodide](https://pyodide.org) (CPython + numpy compiled to WebAssembly) right
in your browser. Pick a dataset, horizon, rolling step and window mode, hit
**Run backtest**, then **Walk** to animate the forecast origin marching forward
across the series — you can literally *watch* leakage-free rolling-origin
evaluation happen.

What it shows, computed live in the tab:

- the full **leaderboard** (MAE / RMSE / MAPE / sMAPE / **MASE**) with per-fold
  **standard deviation** and a **paired-bootstrap significance** marker versus
  the seasonal-naive baseline,
- a **forecast-vs-actual** plot for the leading model, with a shaded scored
  horizon and a **90 % split-conformal prediction band**,
- everything recomputed as you move the sliders.

## Files

| file            | what it is                                                        |
|-----------------|-------------------------------------------------------------------|
| `index.html`    | the whole UI + the JS ⇄ Python bridge (self-contained)            |
| `core.py`       | pure-numpy mirror of the library core (no sklearn / statsmodels)  |
| `datasets.json` | the bundled airline / sunspots / synthetic series as plain arrays |

`core.py` reproduces the packaged `polyglot_forecast` results to the digit for
every shared model (Naive, SeasonalNaive, Drift, TheilSen, and a normal-equations
LinReg); the ETS here is a pure-numpy Holt smoother rather than the statsmodels
Holt-Winters, so it is close but not identical — that difference is called out in
the `core.py` docstring.

## Run it locally

It needs to be *served* (Pyodide fetches `core.py` / `datasets.json`, which
`file://` blocks):

```bash
cd demo
python -m http.server 8000
# open http://localhost:8000
```

## Regenerate `datasets.json`

```bash
python - <<'PY'
import json
from polyglot_forecast import datasets
out = {}
for name in datasets.available():
    s = datasets.load(name)
    out[name] = {"name": s.name, "seasonality": int(s.seasonality),
                 "description": s.description,
                 "values": [round(float(v), 6) for v in s.values]}
json.dump(out, open("demo/datasets.json", "w"), separators=(",", ":"))
PY
```

The `deploy-pages` GitHub Actions workflow publishes this folder to GitHub Pages
on every push to `main`.
