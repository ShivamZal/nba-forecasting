"""Standings and Monte Carlo season simulation (playoff, play-in and seed odds)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import ELO_HCA, elo_expect

EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NY",
        "ORL", "PHI", "TOR", "WSH"}
WEST = {"DAL", "DEN", "GS", "HOU", "LAC", "LAL", "MEM", "MIN", "NO", "OKC", "PHX",
        "POR", "SA", "SAC", "UTAH"}
TEAM_SD = 0.20   # per-simulation uncertainty in team strength, on the log-odds scale


def conference(abbr: str) -> str:
    return "East" if abbr in EAST else "West"


def standings(feats: pd.DataFrame, season: int) -> pd.DataFrame:
    """Current regular-season standings. The NBA Cup final doesn't count, per NBA rules."""
    g = feats[(feats.season == season) & (feats.season_type == 2) & feats.completed
              & (feats.type_abbr != "CC")]
    rows = []
    for side, opp in [("home", "away"), ("away", "home")]:
        won = (g.home_win == 1) if side == "home" else (g.home_win == 0)
        rows.append(pd.DataFrame({"team": g[f"{side}_abbr"], "name": g[f"{side}_name"],
                                  "w": won.astype(int), "l": (~won).astype(int),
                                  "pf": g[f"{side}_score"], "pa": g[f"{opp}_score"]}))
    t = pd.concat(rows).groupby(["team", "name"], as_index=False).sum()
    t["gp"] = t.w + t.l
    t["pct"] = t.w / t.gp
    t["diff_pg"] = (t.pf - t.pa) / t.gp
    t["conf"] = t.team.map(conference)
    t = t.sort_values(["conf", "pct", "diff_pg"], ascending=[True, False, False])
    t["rank"] = t.groupby("conf").cumcount() + 1
    leader = t.groupby("conf").apply(lambda d: (d.w - d.l).max(), include_groups=False)
    t["gb"] = (t.conf.map(leader) - (t.w - t.l)) / 2
    return t.reset_index(drop=True)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def simulate(feats: pd.DataFrame, remaining: pd.DataFrame, season: int,
             n_sims: int = 10_000, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """remaining: future regular-season games with a `model_prob` column (home win prob).

    Returns (summary per team, seed distribution matrix team x seed).
    Tiebreakers are simplified: equal records are broken at random.
    """
    rng = np.random.default_rng(seed)
    st = standings(feats, season)
    teams = sorted(EAST | WEST)
    idx = {t: i for i, t in enumerate(teams)}
    base_w = np.zeros(len(teams))
    for r in st.itertuples():
        base_w[idx[r.team]] = r.w

    # latest Elo per team, for play-in games
    last = feats[feats.season == season].sort_values("start_utc")
    elo = {}
    for side in ("home", "away"):
        e = last.groupby(f"{side}_abbr")[f"{side}_elo"].last()
        for k, v in e.items():
            elo[k] = v

    rem = remaining[(remaining.season_type == 2) & (remaining.type_abbr != "CC")]
    h = rem.home_abbr.map(idx).to_numpy()
    a = rem.away_abbr.map(idx).to_numpy()
    base_logit = _logit(rem.model_prob.to_numpy())

    shock = rng.normal(0, TEAM_SD, size=(n_sims, len(teams)))
    p = 1 / (1 + np.exp(-(base_logit[None, :] + shock[:, h] - shock[:, a])))
    home_won = rng.random(p.shape) < p
    wins = np.tile(base_w, (n_sims, 1))
    np.add.at(wins.T, h, home_won.T)
    np.add.at(wins.T, a, (~home_won).T)

    tiebreak = rng.random(wins.shape) * 1e-3
    score = wins + tiebreak
    seeds = np.zeros_like(wins, dtype=int)
    playoff = np.zeros_like(wins, dtype=bool)
    conf_teams = {"East": [idx[t] for t in sorted(EAST)], "West": [idx[t] for t in sorted(WEST)]}
    for conf, ids in conf_teams.items():
        ids = np.array(ids)
        order = ids[np.argsort(-score[:, ids], axis=1)]          # sims x 15, best first
        for s in range(15):
            seeds[np.arange(n_sims), order[:, s]] = s + 1
        playoff[np.arange(n_sims)[:, None], order[:, :6]] = True
        # play-in: 7v8 winner -> 7 seed; loser vs winner of 9v10 -> 8 seed
        e = np.vectorize(lambda i: elo.get(teams[i], 1500.0))
        s7, s8, s9, s10 = (order[:, k] for k in (6, 7, 8, 9))
        def play(hi, lo):
            ph = np.array([elo_expect(x + ELO_HCA) for x in (e(hi) - e(lo))])
            return rng.random(n_sims) < ph
        w78 = play(s7, s8)
        seven = np.where(w78, s7, s8); loser78 = np.where(w78, s8, s7)
        w910 = play(s9, s10)
        win910 = np.where(w910, s9, s10)
        w_last = play(loser78, win910)
        eight = np.where(w_last, loser78, win910)
        playoff[np.arange(n_sims), seven] = True
        playoff[np.arange(n_sims), eight] = True

    seed_dist = pd.DataFrame(
        [(teams[i], s, (seeds[:, i] == s).mean()) for i in range(len(teams)) for s in range(1, 16)],
        columns=["team", "seed", "prob"])
    summ = pd.DataFrame({
        "team": teams,
        "conf": [conference(t) for t in teams],
        "proj_w": wins.mean(axis=0),
        "proj_w_p10": np.percentile(wins, 10, axis=0),
        "proj_w_p90": np.percentile(wins, 90, axis=0),
        "top6": ((seeds >= 1) & (seeds <= 6)).mean(axis=0),
        "playin": ((seeds >= 7) & (seeds <= 10)).mean(axis=0),
        "make_playoffs": playoff.mean(axis=0),
        "top_seed": (seeds == 1).mean(axis=0),
        "lottery": (seeds >= 11).mean(axis=0),
    })
    summ = summ.merge(st[["team", "name", "w", "l"]], on="team", how="left")
    summ["games_left"] = [((rem.home_abbr == t) | (rem.away_abbr == t)).sum() for t in teams]
    return summ.sort_values(["conf", "proj_w"], ascending=[True, False]), seed_dist
