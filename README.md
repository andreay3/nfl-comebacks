# NFL Comebacks

Tests whether NFL in-game swings follow a Brownian-motion model. The live fair point spread is treated as driftless Brownian motion, and the reflection principle predicts that the peak-to-final drop is half-normal. The notebook checks this against 2018–2025 regular-season play-by-play data from `nflreadpy`, using histograms, Q-Q plots, KS tests and quantile residuals.

## Run it (Windows)

One-time setup:
```
python -m venv nflenv
.\nflenv\Scripts\Activate.ps1
pip install notebook numpy pandas pyarrow scipy matplotlib nflreadpy
```

After that, double-click `Run_NFL_Notebook.bat`.

## Comeback model notebooks

- `NFL_XGBoost_Model.ipynb`: trains an XGBoost model of the trailing team's 4th-quarter win probability (2018–2025) and compares it with nflfastR, ESPN, Kalshi and Polymarket at 6:00 left (2024–25). Launch with `Run_XGBoost_Model.bat`.
- `NFL_Empirical_Rates.ipynb`: measures how often teams that were down big earlier, and are within 1–8 late, actually win compared with `vegas_wp` (1999–2025), then lines those estimates up against the model and every outside source for recent "down 20+" games. Launch with `Run_Empirical_Rates.bat`.

Shared helper code:

| File | What's in it |
|---|---|
| `nfl_data.py` | Cached play-by-play loading, trailing-team expressions, comeback-study samples |
| `comeback_model.py` | Model features, training, and out-of-sample refits |
| `wp_sources.py` | ESPN / Kalshi / Polymarket fetchers with a JSON response cache |
| `wp_eval.py` | Brier / log-loss scoring, bootstrap intervals, calibration vs. `vegas_wp`, chart colors |

Extra packages:
```
pip install polars xgboost scikit-learn shap requests ipywidgets
```

The first run downloads play-by-play into `pbp_cache/` and API responses into `wp_cache/` (both git-ignored), so it is slow; later runs use the cache.
