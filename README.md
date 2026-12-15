# NFL Comebacks

Estimates the chance that the team trailing in the 4th quarter comes back to win, and compares four boosted-tree models on the same data: AdaBoost, scikit-learn gradient boosting, XGBoost and LightGBM.

Everything is in [`NFL_Boosting_Models.ipynb`](NFL_Boosting_Models.ipynb).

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
| AdaBoost (recalibrated) | 0.303 | 0.095 | 0.829 |
| Always predict the average | 0.387 | 0.113 | 0.500 |
| AdaBoost | 0.408 | 0.123 | 0.829 |

Lower log loss and Brier are better; higher AUC is better. XGBoost, LightGBM and gradient boosting are statistically indistinguishable. AdaBoost ranks plays nearly as well, but its raw probabilities are poor until recalibrated.

## Run it (Windows)

```
python -m venv nflenv
.\nflenv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook NFL_Boosting_Models.ipynb
```

The first run downloads play-by-play into `pbp_cache/` (git-ignored). A full run takes about 4–5 minutes on a 4-core machine.
