# NFL Comebacks

Estimates the chance that the team trailing in the 4th quarter comes back to win, and compares four boosted-tree models on the same data: AdaBoost, scikit-learn gradient boosting, XGBoost and LightGBM.

The analysis is in [`NFL_Boosting_Models.ipynb`](NFL_Boosting_Models.ipynb). `market_data.py` fetches the Kalshi and Polymarket prices used in its last section.

## Method

- **Data:** 4th-quarter plays with a non-tied score, 2018–2025, from `nflreadpy`.
- **Features:** time remaining, points behind, timeouts left, possession, and yards to the end zone.
- **Training:** each model is tuned by cross-validation on 2018–2023, with plays from the same game kept together.
- **Testing:** 2024–2025, not used for tuning or fitting.

## Results (2024–2025)

| Model | Log loss | Brier | AUC |
|---|---|---|---|
| XGBoost | 0.297 | 0.093 | 0.836 |
| LightGBM | 0.297 | 0.093 | 0.836 |
| Gradient boosting | 0.298 | 0.094 | 0.836 |
| AdaBoost | 0.302 | 0.094 | 0.831 |
| Always predict the average | 0.387 | 0.113 | 0.500 |

Lower log loss and Brier are better; higher AUC is better. XGBoost, LightGBM and gradient boosting are statistically indistinguishable. AdaBoost is slightly but clearly behind them. Its scores are not probabilities on their own, so it is always fit with a sigmoid that converts them.

## Compared with nflfastR and the betting markets

One play per 2024–2025 game, at 6:00 left, excluding ties. The model is XGBoost trained on 2018–2023. Each row uses only the games that source covers.

| Source | Games | Source log loss | Our log loss | Gap (95% interval) |
|---|---|---|---|---|
| nflfastR `wp` | 540 | 0.278 | 0.287 | −0.009 (−0.019 to 0.000) |
| nflfastR `vegas_wp` | 540 | 0.269 | 0.287 | −0.018 (−0.033 to −0.004) |
| Kalshi (2025 only) | 261 | 0.308 | 0.324 | −0.016 (−0.046 to +0.010) |
| Polymarket | 397 | 0.295 | 0.309 | −0.013 (−0.038 to +0.007) |

A negative gap means the source beat our model. All four did, but only `vegas_wp` by a statistically clear margin. Unlike `vegas_wp` and the markets, our model doesn't know how strong the teams are.

## Run it (Windows)

```
python -m venv nflenv
.\nflenv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook NFL_Boosting_Models.ipynb
```

The first run downloads play-by-play into `pbp_cache/` and market prices into `wp_cache/` (both git-ignored), so it is slow. After that, a full run takes about 5–6 minutes on a 4-core machine.
