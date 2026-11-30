"""XGBoost comeback model: the trailing team's win probability on 4th-quarter plays.

Training rows are 4th-quarter scrimmage plays with a non-tied score; the target is
whether the team trailing on the scoreboard (after the play) went on to win.
"""
import polars as pl
from xgboost import XGBClassifier

from nfl_data import home_leading, trailing_has_ball, trailing_team_won, yards_to_trailing_td

FEATURES = ["game_seconds_remaining", "margin", "trailing_timeouts",
            "trailing_has_ball", "yards_to_trailing_td"]


def build_model_df(pbp, seasons):
    """One row per training play: game_id, season, FEATURES, trailing_team_won."""
    return (
        pbp.filter(
            pl.col("season").is_in(list(seasons))
            & (pl.col("qtr") == 4)
            & (pl.col("total_home_score") != pl.col("total_away_score"))
            & pl.col("play_type").is_in(["run", "pass", "punt", "field_goal"])
            & pl.col("posteam").is_not_null()
            & pl.col("yardline_100").is_not_null()
            & pl.col("game_seconds_remaining").is_not_null()
        )
        .with_columns([
            (pl.col("total_home_score") - pl.col("total_away_score")).abs().alias("margin"),
            pl.when(home_leading).then(pl.col("away_timeouts_remaining"))
              .otherwise(pl.col("home_timeouts_remaining")).alias("trailing_timeouts"),
            trailing_has_ball.cast(pl.Int8).alias("trailing_has_ball"),
            yards_to_trailing_td.alias("yards_to_trailing_td"),
            trailing_team_won.cast(pl.Int8).alias("trailing_team_won"),
        ])
        .select(["game_id", "season", *FEATURES, "trailing_team_won"])
        .drop_nulls()
    )


def new_model():
    return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", random_state=42)


def fit_before(model_df, season):
    """A fresh model trained only on seasons before `season` (honest out-of-sample tests)."""
    train = model_df.filter(pl.col("season") < season)
    return new_model().fit(train.select(FEATURES).to_numpy(), train["trailing_team_won"].to_numpy())


def features_for_team(row, team):
    """Model features for `team` at one play (dict with pbp columns), or None if that
    team isn't trailing on the scoreboard. Same definitions as build_model_df."""
    is_home = team == row["home_team"]
    pts = row["total_home_score"] if is_home else row["total_away_score"]
    opp = row["total_away_score"] if is_home else row["total_home_score"]
    if not pts < opp:
        return None
    has_ball = row["posteam"] == team
    timeouts = row["home_timeouts_remaining"] if is_home else row["away_timeouts_remaining"]
    yards = row["yardline_100"] if has_ball else 100 - row["yardline_100"]
    return [row["game_seconds_remaining"], opp - pts, timeouts, int(has_ball), yards]
