"""Scoring helpers: how well a win probability matches what actually happened."""
import math

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def score(p, yv):
    p = np.clip(p, 0.001, 0.999)                        # avoid log(0) on 0%/100% quotes
    return {"games": len(yv), "brier": brier_score_loss(yv, p), "log_loss": log_loss(yv, p, labels=[0, 1]),
            "auc": roc_auc_score(yv, p) if 0 < yv.sum() < len(yv) else np.nan,
            "avg_pred": p.mean(), "actual_rate": yv.mean()}


def boot_brier_diff(p_src, p_mine, yv, n=2000, seed=0):
    # 95% CI of Brier(source) - Brier(my model) on the same games; < 0 means the source is better
    rng = np.random.default_rng(seed)
    d = (p_src - yv) ** 2 - (p_mine - yv) ** 2
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), *np.percentile(means, [2.5, 97.5])



def calib(rows, pcol="vegas_wp"):
    # Actual vs. predicted win rate, one-sided z-test, and the odds multiplier vs. the model
    r = rows[rows[pcol].notna() & rows["won"].notna()]
    n = len(r)
    if n == 0:
        return dict(n=0)
    y_, p = r["won"].to_numpy(), r[pcol].clip(1e-4, 1 - 1e-4).to_numpy()
    var = (p * (1 - p)).sum()
    z = (y_ - p).sum() / math.sqrt(var)
    off, b = np.log(p / (1 - p)), 0.0
    for _ in range(50):                                  # Newton's method for b
        q = 1 / (1 + np.exp(-(off + b)))
        step = (y_ - q).sum() / (q * (1 - q)).sum()
        b += step
        if abs(step) < 1e-10:
            break
    q = 1 / (1 + np.exp(-(off + b)))
    se = 1 / math.sqrt((q * (1 - q)).sum())
    return dict(n=n, predicted=p.mean(), actual=y_.mean(), gap=y_.mean() - p.mean(),
                gap_ci=1.96 * math.sqrt(var) / n, extra_wins=(y_ - p).sum(),
                p_one_sided=0.5 * math.erfc(z / math.sqrt(2)),
                odds_x=math.exp(b), odds_lo=math.exp(b - 1.96 * se), odds_hi=math.exp(b + 1.96 * se))



# Styler formats for calib() tables
CALIB_FMT = {"predicted": "{:.1%}", "actual": "{:.1%}", "gap": lambda x: f"{100 * x:+.1f}",
             "gap_ci": lambda x: f"±{100 * x:.1f}", "extra_wins": "{:+.1f}", "p_one_sided": "{:.3f}",
             "odds_x": "×{:.2f}", "odds_lo": "×{:.2f}", "odds_hi": "×{:.2f}"}


# Fixed color + marker per source, shared by both notebooks' charts
STYLE = {
    "My model":               ("#257de0", "o"),
    "nflfastR":               ("#f47230", "s"),
    "nflfastR (Vegas)":       ("#00b894", "D"),
    "ESPN":                   ("#f2a600", "^"),
    "Kalshi":                 ("#ee7fac", "v"),
    "Polymarket":             ("#008a17", "X"),
    "Empirical (Vegas adj.)": ("#1f1f1f", "P"),
}
