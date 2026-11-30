"""Play-by-play loading and comeback-study helpers.

load_pbp caches one parquet per season in pbp_cache/ (only PBP_COLS). The current
season's file is re-downloaded when it is more than 12 hours old.
"""
import os
import time
import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import nflreadpy as nfl

PBP_COLS = [
    "game_id", "play_id", "season", "week", "season_type", "game_date", "home_team", "away_team",
    "posteam", "qtr", "quarter_seconds_remaining", "game_seconds_remaining", "time_of_day",
    "play_type", "yardline_100", "score_differential", "total_home_score", "total_away_score",
    "home_timeouts_remaining", "away_timeouts_remaining", "wp", "vegas_wp", "result",
    "home_score", "away_score",
]
_today = dt.date.today()
CURRENT_SEASON = _today.year if _today.month >= 9 else _today.year - 1


def load_pbp(seasons, cache="pbp_cache"):
    os.makedirs(cache, exist_ok=True)
    frames = []
    for s in seasons:
        path = os.path.join(cache, f"play_by_play_{s}.parquet")
        # The current season's file changes every week: refresh it if older than 12 hours
        if s == CURRENT_SEASON and os.path.exists(path) and time.time() - os.path.getmtime(path) > 12 * 3600:
            os.remove(path)
        if not os.path.exists(path):
            print(f"downloading {s} ...")
            nfl.load_pbp([s]).select(PBP_COLS).write_parquet(path)
        frames.append(pl.read_parquet(path))
    return pl.concat(frames, how="diagonal_relaxed")


# ---- Polars expressions: trailing team defined by the current scoreboard ------------
home_leading = pl.col("total_home_score") > pl.col("total_away_score")
away_leading = pl.col("total_away_score") > pl.col("total_home_score")
trailing_has_ball = (
    (home_leading & (pl.col("posteam") == pl.col("away_team")))
    | (away_leading & (pl.col("posteam") == pl.col("home_team")))
)
# Yards from the trailing team's target end zone (low = good for the trailing team)
yards_to_trailing_td = (
    pl.when(trailing_has_ball).then(pl.col("yardline_100")).otherwise(100 - pl.col("yardline_100"))
)
# "result" is home score minus away score at the final whistle
trailing_team_won = (home_leading & (pl.col("result") < 0)) | (away_leading & (pl.col("result") > 0))


# ---- Comeback study: one row per play from the trailing team's point of view ---------
def prepare(pbp, season_types=("REG", "POST")):
    # One row per offensive play in regulation, from the TRAILING team's point of view.
    # deficit / max_deficit use the pre-play score; max_deficit = biggest deficit that
    # team has faced so far in the game. Rows with a tied score have no trailing team.
    d = (pbp.filter(pl.col("season_type").is_in(list(season_types)) & (pl.col("qtr") <= 4)
                    & pl.col("posteam").is_not_null() & pl.col("score_differential").is_not_null()
                    & pl.col("game_seconds_remaining").is_not_null())
            .sort(["game_id", "play_id"]).to_pandas()
            if isinstance(pbp, pl.DataFrame) else pbp.copy())
    d = d.reset_index(drop=True)
    home_margin = np.where(d["posteam"] == d["home_team"], d["score_differential"], -d["score_differential"])
    home_trails, away_trails = home_margin < 0, home_margin > 0
    d["deficit"] = np.abs(home_margin)
    d["trail_team"] = np.where(home_trails, d["home_team"], np.where(away_trails, d["away_team"], None))
    home_max = pd.Series(np.clip(-home_margin, 0, None)).groupby(d["game_id"]).cummax()
    away_max = pd.Series(np.clip(home_margin, 0, None)).groupby(d["game_id"]).cummax()
    d["max_deficit"] = np.where(home_trails, home_max, np.where(away_trails, away_max, np.nan))
    d["trail_has_ball"] = d["posteam"] == d["trail_team"]
    trailing = home_trails | away_trails
    d["vegas_wp"] = np.where(trailing, np.where(d["trail_has_ball"], d["vegas_wp"], 1 - d["vegas_wp"]), np.nan)
    final = np.where(home_trails, d["result"], -d["result"])
    d["won"] = np.where(trailing, np.where(final > 0, 1.0, np.where(final == 0, 0.5, 0.0)), np.nan)
    d.loc[d["result"].isna(), "won"] = np.nan
    d["secs_left"] = d["game_seconds_remaining"]
    return d


def checkpoint_sample(df, secs):
    # First play of each game with <= secs left
    return df[df["secs_left"] <= secs].groupby("game_id", sort=False).head(1)


def first_entry_sample(df, lo, hi, min_def, max_def, min_max_deficit=None):
    # First play with lo <= secs_left <= hi where the trailing team is down min_def..max_def
    r = df[df["secs_left"].between(lo, hi) & df["deficit"].between(min_def, max_def)]
    if min_max_deficit is not None:
        r = r[r["max_deficit"] >= min_max_deficit]
    return r.groupby("game_id", sort=False).head(1)
