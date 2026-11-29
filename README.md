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
