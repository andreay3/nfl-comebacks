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

## Comeback model notebook

`NFL_Comeback_Model.ipynb` trains an XGBoost model of the trailing team's 4th-quarter win probability (2018–2025) and compares it with nflfastR, ESPN, Kalshi and Polymarket at 6:00 left (2024–25). It then measures how often teams that were down big earlier, and are within 1–8 late, actually win compared with `vegas_wp` (1999–2025), and lines those empirical estimates up against every source for recent "down 20+" games.

Extra packages:
```
pip install polars xgboost scikit-learn shap requests
```

Double-click `Run_Comeback_Model.bat`. The first run downloads play-by-play into `pbp_cache/` and API responses into `wp_cache/` (both git-ignored), so it is slow; later runs use the cache.
