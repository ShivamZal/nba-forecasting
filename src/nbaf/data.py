"""Download raw files and load them into a local DuckDB warehouse.

Everything here is *postgame* data (final scores, box scores). Pregame
features are derived from it in features.py using only games that finished
strictly before the game being predicted.
"""
from __future__ import annotations

import datetime as dt
import urllib.request

import duckdb
import pandas as pd

from .config import (BURN_IN_SEASONS, DB_PATH, PROC_DIR, RAW_DIR, SCOPE_SEASONS,
                     SOURCE_BASE, SOURCE_FILES)

ALL_SEASONS = BURN_IN_SEASONS + SCOPE_SEASONS


def download(seasons=ALL_SEASONS, kinds=tuple(SOURCE_FILES), force=False) -> list[str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    got = []
    for season in seasons:
        for kind in kinds:
            rel = SOURCE_FILES[kind].format(season=season)
            dest = RAW_DIR / rel.split("/")[-1]
            if dest.exists() and not force:
                continue
            urllib.request.urlretrieve(f"{SOURCE_BASE}/{rel}", dest)
            got.append(dest.name)
    return got


def _read(kind: str, seasons) -> pd.DataFrame:
    frames = []
    for s in seasons:
        f = RAW_DIR / SOURCE_FILES[kind].format(season=s).split("/")[-1]
        if f.exists():
            frames.append(pd.read_parquet(f))
    return pd.concat(frames, ignore_index=True)


def build_warehouse(seasons=ALL_SEASONS) -> None:
    """Create clean tables: games, team_games, player_games."""
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    sched = _read("schedule", seasons)
    tbox = _read("team_box", seasons)
    pbox = _read("player_box", seasons)

    games = pd.DataFrame({
        "game_id": sched["game_id"].astype("int64"),
        "season": sched["season"].astype(int),
        "season_type": sched["season_type"].astype(int),
        "game_date": pd.to_datetime(sched["game_date"]).dt.date,
        "start_utc": pd.to_datetime(sched["date"], utc=True),
        "neutral_site": sched["neutral_site"].fillna(False).astype(bool),
        "notes": sched["notes_headline"].fillna(""),
        "type_abbr": sched["type_abbreviation"].fillna(""),
        "home_id": sched["home_id"].astype("int64"),
        "away_id": sched["away_id"].astype("int64"),
        "home_abbr": sched["home_abbreviation"],
        "away_abbr": sched["away_abbreviation"],
        "home_name": sched["home_display_name"],
        "away_name": sched["away_display_name"],
        "completed": sched["status_type_completed"].fillna(False).astype(bool),
        "status": sched["status_type_description"],
        "home_score": pd.to_numeric(sched["home_score"], errors="coerce"),
        "away_score": pd.to_numeric(sched["away_score"], errors="coerce"),
    })
    # keep only real NBA teams (drops All-Star / exhibition games vs non-NBA sides)
    nba_ids = set(tbox["team_id"].astype("int64"))
    games = games[games.home_id.isin(nba_ids) & games.away_id.isin(nba_ids)]
    games = games[games.season_type.isin([2, 3, 5])]
    games = games[~games.type_abbr.isin(["ALLSTAR"])]
    games = games.drop_duplicates("game_id").sort_values(["start_utc", "game_id"])
    games.loc[~games.completed, ["home_score", "away_score"]] = None

    tb = tbox.copy()
    tb["game_id"] = tb["game_id"].astype("int64")
    tb["team_id"] = tb["team_id"].astype("int64")
    tb["opponent_team_id"] = tb["opponent_team_id"].astype("int64")
    num = ["team_score", "opponent_team_score", "field_goals_made", "field_goals_attempted",
           "three_point_field_goals_made", "three_point_field_goals_attempted",
           "free_throws_made", "free_throws_attempted", "offensive_rebounds",
           "defensive_rebounds", "total_rebounds", "assists", "turnovers", "total_turnovers", "steals", "blocks"]
    for c in num:
        tb[c] = pd.to_numeric(tb[c], errors="coerce")
    tov = tb["total_turnovers"].fillna(tb["turnovers"])
    tb["total_turnovers"] = tov
    # standard possession estimate (Oliver): FGA - ORB + TOV + 0.44*FTA
    tb["poss"] = (tb["field_goals_attempted"] - tb["offensive_rebounds"]
                  + tov + 0.44 * tb["free_throws_attempted"])
    team_games = tb[["game_id", "season", "season_type", "team_id", "team_abbreviation",
                     "team_home_away", "opponent_team_id", "team_score",
                     "opponent_team_score", "field_goals_made", "field_goals_attempted",
                     "three_point_field_goals_made", "three_point_field_goals_attempted",
                     "free_throws_made", "free_throws_attempted", "offensive_rebounds",
                     "defensive_rebounds", "assists", "poss", "total_rebounds",
                     "steals", "blocks", "total_turnovers"]].rename(
        columns={"team_abbreviation": "team_abbr", "team_home_away": "home_away",
                 "opponent_team_id": "opp_id", "team_score": "pts",
                 "opponent_team_score": "opp_pts", "total_rebounds": "reb",
                 "steals": "stl", "blocks": "blk", "total_turnovers": "tov"})
    team_games["game_date"] = pd.to_datetime(tb["game_date"]).dt.date

    pb = pbox.copy()
    for c in ["minutes", "points", "rebounds", "assists", "field_goals_attempted",
              "three_point_field_goals_made", "free_throws_attempted", "field_goals_made",
              "three_point_field_goals_attempted", "free_throws_made", "steals", "blocks",
              "turnovers", "plus_minus"]:
        pb[c] = pd.to_numeric(pb[c], errors="coerce")
    player_games = pd.DataFrame({
        "game_id": pb["game_id"].astype("int64"),
        "season": pb["season"].astype(int),
        "season_type": pb["season_type"].astype(int),
        "game_date": pd.to_datetime(pb["game_date"]).dt.date,
        "athlete_id": pd.to_numeric(pb["athlete_id"], errors="coerce").astype("Int64"),
        "player": pb["athlete_display_name"],
        "position": pb["athlete_position_abbreviation"],
        "team_id": pb["team_id"].astype("int64"),
        "team_abbr": pb["team_abbreviation"],
        "opp_id": pb["opponent_team_id"].astype("int64"),
        "opp_abbr": pb["opponent_team_abbreviation"],
        "home_away": pb["home_away"],
        "starter": pb["starter"].fillna(False).astype(bool),
        "did_not_play": pb["did_not_play"].fillna(False).astype(bool),
        "minutes": pb["minutes"],
        "pts": pb["points"], "reb": pb["rebounds"], "ast": pb["assists"],
        "fga": pb["field_goals_attempted"], "fg3m": pb["three_point_field_goals_made"],
        "fta": pb["free_throws_attempted"],
        "fgm": pb["field_goals_made"], "fg3a": pb["three_point_field_goals_attempted"],
        "ftm": pb["free_throws_made"], "stl": pb["steals"], "blk": pb["blocks"],
        "tov": pb["turnovers"], "plus_minus": pb["plus_minus"],
    })

    con = duckdb.connect(str(DB_PATH))
    for name, df in [("games", games), ("team_games", team_games),
                     ("player_games", player_games)]:
        con.register("tmp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    con.execute("CREATE OR REPLACE TABLE meta AS SELECT ?::TIMESTAMP AS built_utc",
                [dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)])
    con.close()


def query(sql: str, params=None) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()
