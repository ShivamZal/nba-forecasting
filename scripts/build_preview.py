"""Build a static, read-only HTML preview of the Streamlit app from the processed data.

It mirrors the app's five tabs (Today, Deep stats, Playoff race, Picks tracker, Model
performance) with the same numbers, so the app can be reviewed without running Streamlit.
Filters on the Deep stats tab run in the browser on the embedded box-score logs.
Run: python scripts/build_preview.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nbaf.brief import short_brief  # noqa: E402
from nbaf.config import CURRENT_SEASON, LOG_DIR, PROC_DIR, SOURCE_LABEL  # noqa: E402
from nbaf.model import calibration_table  # noqa: E402
from nbaf.paper import summarize  # noqa: E402

OUT = ROOT / "preview" / "index.html"
TEMPLATE = ROOT / "preview" / "template.html"
ET = "America/New_York"


def load(name):
    p = PROC_DIR / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def sl(s):
    return f"{s - 1}-{str(s)[-2:]}"


def rnd(x, k=1):
    return None if pd.isna(x) else round(float(x), k)


def rec(summ, kind):
    if summ.empty or kind not in set(summ.kind):
        return None
    r = summ[summ.kind == kind].iloc[0]
    return dict(w=int(r.wins), l=int(r.picks - r.wins), hit=rnd(r.hit_rate, 3), pnl=rnd(r.pnl, 2),
                roi=rnd(r.roi, 3))


def today(up, pp, picks, retro):
    games = []
    for _, g in up.sort_values("start_utc").iterrows():
        t = pd.Timestamp(g.start_utc).tz_convert(ET)
        d = pp[(pp.game_id == g.game_id) & (pp.min_season >= 20)].sort_values("pts_p50", ascending=False)
        d = d.groupby("team_abbr").head(3)
        games.append(dict(
            day=t.strftime("%A, %b %-d"), time=t.strftime("%-I:%M %p"), away=g.away_abbr, home=g.home_abbr,
            p=rnd(g.model_prob, 4), brief=short_brief(g),
            det=[["Net rating (season)", f"{g.away_ortg - g.away_drtg:+.1f}", f"{g.home_ortg - g.home_drtg:+.1f}"],
                 ["Net rating (last 10)", f"{g.away_net_form:+.1f}", f"{g.home_net_form:+.1f}"],
                 ["Days of rest", str(int(g.away_rest)), str(int(g.home_rest))],
                 ["Back-to-back", "Yes" if g.away_b2b else "No", "Yes" if g.home_b2b else "No"]],
            players=[[f"{r.player} ({r.team_abbr})", rnd(r.pts_p50), f"{r.pts_p10:.0f}-{r.pts_p90:.0f}",
                      rnd(r.reb_p50), rnd(r.ast_p50)] for r in d.itertuples()]))
    latest = picks[picks.slate_date == picks.slate_date.max()] if not picks.empty else picks
    fs, rs = summarize(picks), summarize(retro)
    hist = []
    for slate, d in picks.sort_values("slate_date", ascending=False).groupby("slate_date", sort=False):
        hist.append(dict(day=pd.Timestamp(slate).strftime("%A, %b %-d"),
                         saved=pd.Timestamp(d.logged_utc.iloc[0]).tz_convert(ET).strftime("%b %d, %-I:%M %p ET"),
                         picks=[dict(kind=r.kind, desc=r.desc, p=rnd(r.prob, 3), status=r.status,
                                     pnl=rnd(r.pnl, 2)) for r in d.itertuples()]))
    r = retro[retro.status.isin(["win", "loss"])].sort_values("slate_date")
    daily = r.groupby(["slate_date", "kind"]).pnl.sum().unstack(fill_value=0).cumsum()
    curve = {k: [str(x)[:10] for x in daily.index] if k == "x" else [rnd(v, 2) for v in daily[k]]
             for k in ["x"] + list(daily.columns)}
    by_season = []
    for sea, x in retro.groupby("season"):
        a = summarize(x)
        by_season.append(dict(season=sl(sea), rows=[dict(kind=k, **rec(a, k)) for k in a.kind]))
    kinds = ["Moneyline", "Player prop", "Mixed parlay", "All"]
    return dict(games=games,
                picks=[dict(kind=r.kind, desc=r.desc, p=rnd(r.prob, 3), status=r.status) for r in latest.itertuples()],
                live={k: rec(fs, k) for k in kinds}, retro={k: rec(rs, k) for k in kinds},
                history=hist, curve=curve, by_season=by_season)


def deep(pl, tl, pp):
    cur = pl[pl.season == CURRENT_SEASON]
    g = cur.groupby("athlete_id").agg(n=("pts", "size"), m=("min", "mean"), ppg=("pts", "mean"))
    keep = g[(g.n >= 5) & (g.m >= 10)].sort_values("ppg", ascending=False)
    pl = pl[pl.athlete_id.isin(keep.index)].sort_values("game_date").groupby("athlete_id").tail(60)
    last = pl.groupby("athlete_id").tail(1).set_index("athlete_id")
    players = []
    for pid in keep.index:
        nxt = pp[pp.athlete_id == pid]
        n = None
        if not nxt.empty:
            r = nxt.iloc[0]
            n = dict(opp=("vs " if r.home_away == "home" else "@ ") + r.opp_abbr, pts=rnd(r.pts_p50),
                     lo=round(float(r.pts_p10)), hi=round(float(r.pts_p90)), reb=rnd(r.reb_p50), ast=rnd(r.ast_p50))
        players.append(dict(id=int(pid), name=last.loc[pid, "player"], team=last.loc[pid, "team"], next=n))
    pcols = ["season", "date", "opp", "ha", "res", "score", "min", "pts", "reb", "ast", "stl", "blk", "tov",
             "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pm"]
    prow = {}
    for pid, d in pl.groupby("athlete_id"):
        prow[int(pid)] = [[int(r.season), r.game_date.strftime("%Y-%m-%d"), r.opp, r.home_away[0], r.result, r.score,
                           int(r.min), int(r.pts), int(r.reb), int(r.ast), int(r.stl), int(r.blk), int(r.tov),
                           int(r.fgm), int(r.fga), int(r.fg3m), int(r.fg3a), int(r.ftm), int(r.fta),
                           int(r.plus_minus)] for r in d.itertuples()]
    tcols = ["season", "date", "opp", "ha", "res", "pts", "opp_pts", "net", "pace", "fgm", "fga", "fg3m", "fg3a",
             "reb", "ast", "tov"]
    trow = {}
    for team, d in tl.groupby("team"):
        trow[team] = [[int(r.season), r.game_date.strftime("%Y-%m-%d"), r.opp, r.home_away[0], r.result,
                       int(r.pts), int(r.opp_pts), rnd(r.net), rnd(r.pace), int(r.fgm), int(r.fga), int(r.fg3m),
                       int(r.fg3a), int(r.reb), int(r.ast), int(r.tov)] for r in d.itertuples()]
    return dict(season=CURRENT_SEASON, players=players, pcols=pcols, plogs=prow, tcols=tcols, tlogs=trow)


def playoffs(stand, sim, seeds):
    out = {}
    for conf in ("East", "West"):
        m = sim[sim.conf == conf].merge(stand[["team", "rank"]], on="team").sort_values("rank")
        sd = seeds[seeds.team.isin(m.team)]
        order = m.sort_values("proj_w", ascending=False).team.tolist()
        piv = sd.pivot(index="team", columns="seed", values="prob").reindex(order).fillna(0)
        out[conf] = dict(rows=[dict(seed=int(r.rank), name=r.name, rec=f"{int(r.w)}-{int(r.l)}",
                                    po=rnd(r.make_playoffs, 3), pi=rnd(r.playin, 3), wins=int(round(r.proj_w)))
                               for r in m.itertuples()],
                         heat=dict(teams=order, seeds=[int(c) for c in piv.columns],
                                   z=[[round(float(v), 3) for v in row] for row in piv.values]))
    return out


def model(summary, preds, psum, coefs, feats):
    m = summary[summary.model == "Model (logistic)"].sort_values("season")
    t = calibration_table(preds, "model_prob")
    cur = preds[preds.test_season == CURRENT_SEASON].copy()
    cur["correct"] = ((cur.model_prob >= .5) == (cur.home_win == 1)).astype(float)
    cur["week"] = pd.to_datetime(cur.game_date).dt.to_period("W-SUN").dt.start_time
    w = cur.groupby("week").agg(games=("correct", "size"), correct=("correct", "sum")).reset_index()
    w["week_acc"] = w.correct / w.games
    w["run_acc"] = w.correct.cumsum() / w.games.cumsum()
    log = pd.read_csv(LOG_DIR / "predictions_log.csv").merge(
        feats[["game_id", "completed", "home_win"]], on="game_id", how="left")
    log = log.sort_values("start_utc")
    names = {"elo_diff": "Elo gap", "home_court": "Home court", "net_season_diff": "Season net rating gap",
             "net_form_diff": "Last-10 net rating gap", "rest_diff": "Rest gap",
             "home_b2b": "Home on back-to-back", "away_b2b": "Away on back-to-back"}
    c = coefs.sort_values("coef_std")
    p = psum.copy()
    return dict(
        seasons=[dict(season=sl(r.season), acc=rnd(r.accuracy, 4), games=int(r.games)) for r in m.itertuples()],
        score=[dict(season=sl(r.season), model=r.model, games=int(r.games), acc=rnd(r.accuracy, 4),
                    brier=rnd(r.brier, 4), ll=rnd(r.log_loss, 4)) for r in summary.itertuples()],
        calib=dict(pred=[rnd(x, 4) for x in t.pred], actual=[rnd(x, 4) for x in t.actual],
                   games=[int(x) for x in t.games]),
        weeks=dict(x=[d.strftime("%Y-%m-%d") for d in w.week], week=[rnd(x, 4) for x in w.week_acc],
                   run=[rnd(x, 4) for x in w.run_acc], games=[int(x) for x in w.games],
                   correct=int(w.correct.sum()), total=int(w.games.sum())),
        live=[dict(tip=pd.Timestamp(r.start_utc).tz_convert(ET).strftime("%b %d %-I:%M %p"),
                   m=f"{r.away_abbr} @ {r.home_abbr}", p=rnd(r.home_win_prob, 3), pick=r.pick,
                   res="Pending" if r.completed is not True else
                   ("Hit" if (r.home_win_prob >= .5) == (r.home_win == 1) else "Miss")) for r in log.itertuples()],
        props=[dict(season=sl(r.season), stat=str(r.stat),
                    rows=int(r.rows), mae=rnd(r.mae_model, 2), avg=rnd(r.mae_season_avg, 2),
                    l5=rnd(r.mae_last5, 2), cov=rnd(r.coverage_80, 3)) for r in p.itertuples()],
        coefs=dict(y=[names.get(f, f) for f in c.feature], x=[rnd(x, 3) for x in c.coef_std]))


def build():
    feats = load("features")
    last = pd.Timestamp(feats.loc[feats.completed, "game_date"].max())
    data = dict(
        today=today(load("upcoming"), load("props_upcoming"), load("paper_settled"), load("paper_retro")),
        deep=deep(load("player_logs"), load("team_logs"), load("props_upcoming")),
        playoffs=playoffs(load("standings"), load("sim_summary"), load("sim_seeds")),
        model=model(load("backtest_summary"), load("backtest_preds"), load("props_backtest_summary"),
                    load("coefficients"), feats),
        meta=dict(through=last.strftime("%b %d, %Y"), season=sl(CURRENT_SEASON), source=SOURCE_LABEL))
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    doc = TEMPLATE.read_text().replace("/*__DATA__*/null", blob)
    OUT.write_text(doc)
    print(OUT, f"{len(doc) / 1024:.0f} KB")


if __name__ == "__main__":
    build()
