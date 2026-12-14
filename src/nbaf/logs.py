"""Game logs for the Deep stats page, straight from the box scores (no modeling)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .config import CURRENT_SEASON, PROC_DIR

LOG_SEASONS = [CURRENT_SEASON - 1, CURRENT_SEASON]  # enough history for a last-20 window


def _div(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def player_logs() -> pd.DataFrame:
    p = data.query(
        "SELECT p.*, g.home_score, g.away_score, g.start_utc FROM player_games p "
        "JOIN games g USING (game_id) WHERE p.season IN (SELECT UNNEST(?)) "
        "AND NOT p.did_not_play AND p.minutes > 0 AND g.completed",
        [LOG_SEASONS])
    team_pts = np.where(p.home_away == "home", p.home_score, p.away_score)
    opp_pts = np.where(p.home_away == "home", p.away_score, p.home_score)
    out = pd.DataFrame({
        "game_id": p.game_id, "season": p.season, "game_date": pd.to_datetime(p.game_date),
        "athlete_id": p.athlete_id.astype("int64"), "player": p.player, "position": p.position,
        "team": p.team_abbr, "opp": p.opp_abbr, "home_away": p.home_away,
        "result": np.where(team_pts > opp_pts, "W", "L"),
        "score": pd.Series(team_pts).astype(int).astype(str) + "-" + pd.Series(opp_pts).astype(int).astype(str),
        "starter": p.starter, "min": p.minutes, "pts": p.pts, "reb": p.reb, "ast": p.ast,
        "stl": p.stl, "blk": p.blk, "tov": p.tov, "fgm": p.fgm, "fga": p.fga,
        "fg3m": p.fg3m, "fg3a": p.fg3a, "ftm": p.ftm, "fta": p.fta, "plus_minus": p.plus_minus,
    })
    return out.sort_values(["athlete_id", "game_date"]).reset_index(drop=True)


def team_logs() -> pd.DataFrame:
    t = data.query(
        "SELECT t.*, o.team_abbr AS opp_abbr, o.poss AS opp_poss FROM team_games t "
        "JOIN team_games o ON o.game_id = t.game_id AND o.team_id = t.opp_id "
        "JOIN games g ON g.game_id = t.game_id "
        "WHERE t.season IN (SELECT UNNEST(?)) AND g.completed", [LOG_SEASONS])
    poss = (t.poss + t.opp_poss) / 2
    out = pd.DataFrame({
        "game_id": t.game_id, "season": t.season, "game_date": pd.to_datetime(t.game_date),
        "team": t.team_abbr, "opp": t.opp_abbr, "home_away": t.home_away,
        "result": np.where(t.pts > t.opp_pts, "W", "L"),
        "pts": t.pts, "opp_pts": t.opp_pts, "margin": t.pts - t.opp_pts,
        "ortg": 100 * _div(t.pts, poss), "drtg": 100 * _div(t.opp_pts, poss),
        "pace": poss, "reb": t.reb, "ast": t.assists, "stl": t.stl, "blk": t.blk, "tov": t.tov,
        "fgm": t.field_goals_made, "fga": t.field_goals_attempted,
        "fg3m": t.three_point_field_goals_made, "fg3a": t.three_point_field_goals_attempted,
        "ftm": t.free_throws_made, "fta": t.free_throws_attempted,
    })
    out["net"] = out.ortg - out.drtg
    return out.sort_values(["team", "game_date"]).reset_index(drop=True)


def write() -> None:
    player_logs().to_parquet(PROC_DIR / "player_logs.parquet", index=False)
    team_logs().to_parquet(PROC_DIR / "team_logs.parquet", index=False)


def summarize(d: pd.DataFrame, cols) -> dict:
    """Per-game averages plus shooting percentages from totals (not averaged percentages)."""
    s = {c: d[c].mean() for c in cols if c in d}
    for made, att, name in [("fgm", "fga", "fg_pct"), ("fg3m", "fg3a", "fg3_pct"), ("ftm", "fta", "ft_pct")]:
        if made in d and d[att].sum() > 0:
            s[name] = d[made].sum() / d[att].sum()
    return s
