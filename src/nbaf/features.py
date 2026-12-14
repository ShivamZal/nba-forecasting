"""Pregame features.

Rule: every feature for a game is computed only from games that were already
final before that game tipped off. Ratings are updated *after* a game is
recorded, so the row for game N never sees game N's result.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import query

ELO_INIT = 1500.0
ELO_K = 20.0
ELO_HCA = 70.0          # home-court advantage in Elo points
ELO_CARRY = 0.75        # share of rating kept between seasons
FORM_WINDOW = 10        # games in the rolling net-rating window
NET_PRIOR_GAMES = 8     # shrink early-season net rating toward 0
REST_CAP = 5


def elo_expect(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def _mov_mult(mov: float, elo_diff_winner: float) -> float:
    return ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)


def build_features() -> pd.DataFrame:
    """One row per game (completed and upcoming) with pregame features."""
    g = query("SELECT * FROM games ORDER BY start_utc, game_id")
    tg = query("SELECT game_id, team_id, pts, opp_pts, poss FROM team_games")
    # per-team possession-based net rating for each completed game
    tg = tg.merge(tg[["game_id", "team_id", "poss"]].rename(
        columns={"team_id": "opp_id_", "poss": "opp_poss"}), on="game_id")
    tg = tg[tg.team_id != tg.opp_id_]
    tg["game_poss"] = (tg.poss + tg.opp_poss) / 2
    tg["ortg"] = 100 * tg.pts / tg.game_poss
    tg["drtg"] = 100 * tg.opp_pts / tg.game_poss
    tg_idx = {(r.game_id, r.team_id): r for r in tg.itertuples()}

    elo: dict[int, float] = {}
    season_of: dict[int, int] = {}
    last_date: dict[int, object] = {}
    hist: dict[int, list] = {}   # (ortg, drtg, poss) of this season's games
    rows = []
    for r in g.itertuples():
        for t in (r.home_id, r.away_id):
            if t not in elo:
                elo[t] = ELO_INIT
            if season_of.get(t) != r.season:
                if t in season_of:
                    elo[t] = ELO_CARRY * elo[t] + (1 - ELO_CARRY) * ELO_INIT
                season_of[t] = r.season
                hist[t] = []
                last_date[t] = None

        def team_feats(t):
            h = hist[t]
            n = len(h)
            if n:
                o = np.array([x[0] for x in h]); d = np.array([x[1] for x in h])
                p = np.array([x[2] for x in h])
                net_season = (o - d).sum() / (n + NET_PRIOR_GAMES)
                k = h[-FORM_WINDOW:]
                net_form = sum(x[0] - x[1] for x in k) / (len(k) + 3)
                ortg = (o.sum() + 3 * 114) / (n + 3)
                drtg = (d.sum() + 3 * 114) / (n + 3)
                pace = (p.sum() + 3 * 99) / (n + 3)
            else:
                net_season = net_form = 0.0
                ortg = drtg = 114.0
                pace = 99.0
            ld = last_date[t]
            rest = REST_CAP if ld is None else min((r.game_date - ld).days, REST_CAP)
            return dict(elo=elo[t], net_season=net_season, net_form=net_form,
                        ortg=ortg, drtg=drtg, pace=pace, rest=rest, gp=n)

        hf, af = team_feats(r.home_id), team_feats(r.away_id)
        hca = 0.0 if r.neutral_site else 1.0
        row = dict(
            game_id=r.game_id, season=r.season, season_type=r.season_type,
            game_date=r.game_date, start_utc=r.start_utc, notes=r.notes,
            type_abbr=r.type_abbr, completed=r.completed,
            home_id=r.home_id, away_id=r.away_id, home_abbr=r.home_abbr,
            away_abbr=r.away_abbr, home_name=r.home_name, away_name=r.away_name,
            neutral_site=r.neutral_site, home_court=hca,
            home_score=r.home_score, away_score=r.away_score,
            **{f"home_{k}": v for k, v in hf.items()},
            **{f"away_{k}": v for k, v in af.items()},
        )
        row["elo_diff"] = hf["elo"] - af["elo"]
        row["elo_prob"] = elo_expect(row["elo_diff"] + ELO_HCA * hca)
        row["net_season_diff"] = hf["net_season"] - af["net_season"]
        row["net_form_diff"] = hf["net_form"] - af["net_form"]
        row["rest_diff"] = hf["rest"] - af["rest"]
        row["home_b2b"] = float(hf["rest"] == 1)
        row["away_b2b"] = float(af["rest"] == 1)
        row["playoffs"] = float(r.season_type == 3)
        row["home_win"] = (float(r.home_score > r.away_score) if r.completed else np.nan)
        rows.append(row)

        # rest for later games comes from the schedule (known in advance)
        if r.completed or r.start_utc > pd.Timestamp.now(tz="UTC"):
            for t in (r.home_id, r.away_id):
                last_date[t] = r.game_date

        # ---- postgame updates (only once the game is final) ----
        if r.completed and not (pd.isna(r.home_score) or pd.isna(r.away_score)):
            mov = r.home_score - r.away_score
            exp = row["elo_prob"]
            act = 1.0 if mov > 0 else 0.0
            winner_diff = (row["elo_diff"] + ELO_HCA * hca) * (1 if mov > 0 else -1)
            delta = ELO_K * _mov_mult(mov, winner_diff) * (act - exp)
            elo[r.home_id] += delta
            elo[r.away_id] -= delta
            for t in (r.home_id, r.away_id):
                x = tg_idx.get((r.game_id, t))
                if x is not None and not math.isnan(x.ortg):
                    hist[t].append((x.ortg, x.drtg, x.game_poss))

    feats = pd.DataFrame(rows)
    return feats


FEATURES = ["elo_diff", "home_court", "net_season_diff", "net_form_diff",
            "rest_diff", "home_b2b", "away_b2b"]
