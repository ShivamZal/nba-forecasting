"""Player projections for points, rebounds and assists with 80% ranges.

Gradient boosting point projections on pregame features, with 80% ranges
from out-of-fold error quantiles. Every rolling feature is shifted so a game never sees its own box
score. Projections assume the player plays: there is no free injury feed here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import query

STATS = ["pts", "reb", "ast"]
STAT_NAMES = {"pts": "Points", "reb": "Rebounds", "ast": "Assists"}
FIRST_TRAIN_SEASON = 2024


def _player_frame() -> pd.DataFrame:
    p = query("""
        SELECT pg.*, g.start_utc
        FROM player_games pg JOIN games g USING (game_id)
        WHERE NOT pg.did_not_play AND pg.minutes > 0
        ORDER BY pg.athlete_id, g.start_utc""")
    return p


def _opp_allowed(p: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date stats each defense allowed, relative to league, pregame."""
    t = p.groupby(["game_id", "season", "opp_id", "start_utc"], as_index=False)[STATS].sum()
    t = t.sort_values("start_utc")
    out = t[["game_id", "opp_id"]].copy()
    for s in STATS:
        team_prev = t.groupby(["opp_id", "season"])[s].transform(
            lambda x: x.shift(1).expanding().mean())
        league_prev = t.groupby("season")[s].transform(lambda x: x.shift(1).expanding().mean())
        out[f"opp_{s}_factor"] = (team_prev / league_prev).fillna(1.0)
    return out


def _roll(g: pd.Series, n: int) -> pd.Series:
    return g.shift(1).rolling(n, min_periods=1).mean()


def build_player_features(p: pd.DataFrame | None = None) -> pd.DataFrame:
    p = _player_frame() if p is None else p
    p = p.sort_values(["athlete_id", "start_utc"]).copy()
    grp = p.groupby(["athlete_id", "season"])
    p["gp"] = grp.cumcount()
    p["min_l5"] = grp["minutes"].transform(lambda x: _roll(x, 5))
    p["min_l10"] = grp["minutes"].transform(lambda x: _roll(x, 10))
    p["min_season"] = grp["minutes"].transform(lambda x: x.shift(1).expanding().mean())
    p["starter_l5"] = grp["starter"].transform(lambda x: _roll(x.astype(float), 5))
    for s in STATS:
        p[f"{s}_l5"] = grp[s].transform(lambda x: _roll(x, 5))
        p[f"{s}_l10"] = grp[s].transform(lambda x: _roll(x, 10))
        p[f"{s}_season"] = grp[s].transform(lambda x: x.shift(1).expanding().mean())
        tot = grp[s].transform(lambda x: x.shift(1).cumsum())
        mins = grp["minutes"].transform(lambda x: x.shift(1).cumsum())
        p[f"{s}_per36"] = 36 * tot / mins
    # last season's per-game numbers help early in a season
    prev = p.groupby(["athlete_id", "season"])[STATS + ["minutes"]].mean().reset_index()
    prev["season"] += 1
    prev = prev.rename(columns={s: f"{s}_prev" for s in STATS + ["minutes"]})
    p = p.merge(prev, on=["athlete_id", "season"], how="left")
    p["rest"] = grp["start_utc"].diff().dt.days.clip(upper=5)
    p["home"] = (p.home_away == "home").astype(float)
    p = p.merge(_opp_allowed(p), on=["game_id", "opp_id"], how="left")
    return p[p.gp >= 3].copy()   # need a few games of history


def feature_cols(stat: str) -> list[str]:
    return ["gp", "min_l5", "min_l10", "min_season", "minutes_prev", "starter_l5", "rest",
            "home", f"{stat}_l5", f"{stat}_l10", f"{stat}_season", f"{stat}_per36",
            f"{stat}_prev", f"opp_{stat}_factor"]


def _model():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=80,
                                         early_stopping=False, random_state=0)


N_BINS = 10


def fit_models(train: pd.DataFrame) -> dict:
    """Point model per stat, plus residual quantiles from out-of-fold predictions.

    The 80% range is the projection plus the 10th / 90th percentile of
    out-of-fold errors among players with similar projections (10 bins).
    """
    from sklearn.model_selection import GroupKFold, cross_val_predict
    models = {}
    for s in STATS:
        X, y = train[feature_cols(s)], train[s]
        oof = cross_val_predict(_model(), X, y, groups=train["game_date"].astype(str),
                                cv=GroupKFold(n_splits=4))
        edges = np.unique(np.quantile(oof, np.linspace(0, 1, N_BINS + 1)))
        b = np.clip(np.searchsorted(edges, oof, side="right") - 1, 0, len(edges) - 2)
        res = y.to_numpy() - oof
        q = pd.DataFrame({"b": b, "r": res}).groupby("b").r.quantile([.1, .9]).unstack()
        models[s] = dict(point=_model().fit(X, y), edges=edges,
                         lo=q[0.1].reindex(range(len(edges) - 1)).ffill().bfill().to_numpy(),
                         hi=q[0.9].reindex(range(len(edges) - 1)).ffill().bfill().to_numpy())
    return models


def predict(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for s in STATS:
        m = models[s]
        pt = np.clip(m["point"].predict(out[feature_cols(s)]), 0, None)
        b = np.clip(np.searchsorted(m["edges"], pt, side="right") - 1, 0, len(m["edges"]) - 2)
        out[f"{s}_p50"] = pt
        out[f"{s}_p10"] = np.clip(pt + m["lo"][b], 0, None)
        out[f"{s}_p90"] = np.clip(pt + m["hi"][b], 0, None)
    return out


def backtest(feats: pd.DataFrame, seasons=(2025, 2026, 2027)):
    preds, rows = [], []
    for S in seasons:
        train = feats[(feats.season >= FIRST_TRAIN_SEASON) & (feats.season < S)]
        test = feats[feats.season == S]
        if train.empty or test.empty:
            continue
        pr = predict(fit_models(train), test)
        pr["test_season"] = S
        preds.append(pr)
        for s in STATS:
            y = pr[s]
            rows.append(dict(
                season=S, stat=STAT_NAMES[s], rows=len(pr),
                mae_model=float((y - pr[f"{s}_p50"]).abs().mean()),
                mae_season_avg=float((y - pr[f"{s}_season"]).abs().mean()),
                mae_last5=float((y - pr[f"{s}_l5"]).abs().mean()),
                coverage_80=float(((y >= pr[f"{s}_p10"]) & (y <= pr[f"{s}_p90"])).mean()),
            ))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(rows)


def prob_over(row: pd.Series, stat: str, line: float) -> float:
    """P(stat > line) from the three quantiles, via a piecewise-linear CDF with tails."""
    q10, q50, q90 = row[f"{stat}_p10"], row[f"{stat}_p50"], row[f"{stat}_p90"]
    xs = np.array([q10 - (q50 - q10) * 1.5, q10, q50, q90, q90 + (q90 - q50) * 1.5])
    cs = np.array([0.0, 0.10, 0.50, 0.90, 1.0])
    xs = np.maximum.accumulate(xs + np.arange(5) * 1e-6)
    return float(1 - np.interp(line, xs, cs))


def upcoming_frame(upcoming_games: pd.DataFrame, p: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature rows for each team's next game, for players in its recent rotation.

    Candidates: players who logged minutes in at least 2 of their team's last 3
    games and in the team's most recent game. There is no injury feed, so a
    projection means "if he plays".
    """
    p = _player_frame() if p is None else p
    cur = p[p.season == p.season.max()]
    rows = []
    nxt = upcoming_games.sort_values("start_utc")
    for side in ("home", "away"):
        for r in nxt.drop_duplicates(f"{side}_id").itertuples():
            team = getattr(r, f"{side}_id")
            tg = cur[cur.team_id == team]
            last3 = tg.drop_duplicates("game_id").sort_values("start_utc").game_id.tail(3).tolist()
            if not last3:
                continue
            recent = tg[tg.game_id.isin(last3)]
            cnt = recent.groupby("athlete_id").game_id.nunique()
            in_last = set(recent[recent.game_id == last3[-1]].athlete_id)
            keep = [a for a, c in cnt.items() if c >= 2 and a in in_last]
            info = recent[recent.athlete_id.isin(keep)].sort_values("start_utc").groupby(
                "athlete_id").tail(1)
            opp = r.away_id if side == "home" else r.home_id
            opp_abbr = r.away_abbr if side == "home" else r.home_abbr
            for x in info.itertuples():
                rows.append(dict(game_id=r.game_id, season=r.season, season_type=r.season_type,
                                 game_date=r.game_date, start_utc=r.start_utc,
                                 athlete_id=x.athlete_id, player=x.player, position=x.position,
                                 team_id=team, team_abbr=x.team_abbr, opp_id=opp,
                                 opp_abbr=opp_abbr, home_away=side, starter=x.starter,
                                 did_not_play=False))
    if not rows:
        return pd.DataFrame()
    fut = pd.DataFrame(rows)
    # only each team's next game, so the opponent factor is purely pregame
    fut = fut.sort_values("start_utc").drop_duplicates(["athlete_id"])
    allp = pd.concat([p, fut], ignore_index=True)
    feats = build_player_features(allp)
    return feats[feats.game_id.isin(fut.game_id) & feats[STATS[0]].isna()]
