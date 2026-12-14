"""Daily paper-trading forward test: 3 simulated $10 picks per day.

- Moneyline: the game the model is most confident about.
- Player prop: the over/under the model is most confident about, against a
  reference line equal to the player's season-to-date average (rounded to .5).
  This is NOT a sportsbook line; no free odds feed is reachable here.
- Mixed parlay: the top moneyline leg plus the best prop from a different game.

Payouts use the model's own fair odds (no vig), so if the model is perfectly
calibrated the expected P&L is $0. Positive P&L over time means the model was
under-confident on its picks, negative means over-confident. Picks are
appended to an append-only log before the first involved game tips off.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import props
from .config import LOG_DIR

STAKE = 10.0
MIN_MINUTES = 20.0        # only rotation players for prop picks
# Picking the single most confident prop out of hundreds each day overstates its
# probability (winner's curse). This factor shrinks prop probabilities toward 50%;
# it was fit on the 2025-26 retro test (hit rate 72.8% vs 79.8% predicted) and is
# checked out of sample on 2026-27.
PROP_SHRINK = 0.76
PAPER_LOG = LOG_DIR / "paper_picks.csv"
ODDS_LABEL = "Model fair odds (no sportsbook line, no vig)"


def ref_line(avg: float) -> float:
    return math.floor(avg) + 0.5


def american(p: float) -> str:
    if p <= 0 or p >= 1:
        return "n/a"
    return f"-{round(100 * p / (1 - p))}" if p >= .5 else f"+{round(100 * (1 - p) / p)}"


def ml_candidates(games: pd.DataFrame) -> pd.DataFrame:
    g = games.copy()
    g["side"] = np.where(g.model_prob >= .5, g.home_abbr, g.away_abbr)
    g["prob"] = np.where(g.model_prob >= .5, g.model_prob, 1 - g.model_prob)
    g["desc"] = g.side + " moneyline (" + g.away_abbr + " @ " + g.home_abbr + ")"
    return g.sort_values("prob", ascending=False)


def prop_candidates(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pp = pp[pp.min_season >= MIN_MINUTES]
    for r in pp.itertuples(index=False):
        rr = pd.Series(r._asdict())
        for s in props.STATS:
            avg = rr[f"{s}_season"]
            if pd.isna(avg) or avg < 1:
                continue
            line = ref_line(avg)
            po = 0.5 + PROP_SHRINK * (props.prob_over(rr, s, line) - 0.5)
            side, prob = ("over", po) if po >= .5 else ("under", 1 - po)
            rows.append(dict(game_id=rr.game_id, athlete_id=rr.athlete_id, player=rr.player,
                             team=rr.team_abbr, stat=s, line=line, side=side, prob=prob,
                             proj=rr[f"{s}_p50"], p10=rr[f"{s}_p10"], p90=rr[f"{s}_p90"],
                             desc=f"{rr.player} {side} {line} {props.STAT_NAMES[s].lower()}"))
    return pd.DataFrame(rows).sort_values("prob", ascending=False) if rows else pd.DataFrame()


def make_picks(games: pd.DataFrame, pp: pd.DataFrame) -> list[dict]:
    """games: today's games with model_prob. pp: player projections for them."""
    picks = []
    ml = ml_candidates(games)
    pc = prop_candidates(pp)
    if not ml.empty:
        a = ml.iloc[0]
        picks.append(dict(kind="Moneyline", prob=a.prob, legs=[dict(
            type="ml", game_id=int(a.game_id), side=a.side, prob=float(a.prob), desc=a.desc)]))
    if not pc.empty:
        b = pc.iloc[0]
        picks.append(dict(kind="Player prop", prob=b.prob, legs=[_prop_leg(b)]))
    if not ml.empty and not pc.empty:
        a = ml.iloc[0]
        others = pc[pc.game_id != a.game_id]
        if not others.empty:
            b = others.iloc[0]
            p = float(a.prob * b.prob)   # legs from different games, treated as independent
            picks.append(dict(kind="Mixed parlay", prob=p, legs=[
                dict(type="ml", game_id=int(a.game_id), side=a.side, prob=float(a.prob),
                     desc=a.desc), _prop_leg(b)]))
    return picks


def _prop_leg(b) -> dict:
    return dict(type="prop", game_id=int(b.game_id), athlete_id=int(b.athlete_id),
                stat=b.stat, line=float(b.line), side=b.side, prob=float(b.prob),
                proj=round(float(b.proj), 1), range=[round(float(b.p10), 1), round(float(b.p90), 1)],
                desc=b.desc)


def log_picks(picks: list[dict], slate_date: str, games: pd.DataFrame, now: pd.Timestamp) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(PAPER_LOG) if PAPER_LOG.exists() else pd.DataFrame(columns=["pick_id"])
    starts = games.set_index("game_id").start_utc
    rows = []
    for p in picks:
        pid = f"{slate_date}-{p['kind'].lower().replace(' ', '_')}"
        if pid in set(old.pick_id):
            continue
        first_tip = min(starts[l["game_id"]] for l in p["legs"])
        if first_tip <= now:
            continue                     # never log a pick after tip-off
        rows.append(dict(pick_id=pid, logged_utc=now.isoformat(), slate_date=slate_date,
                         kind=p["kind"], first_tip_utc=first_tip.isoformat(),
                         prob=round(p["prob"], 4), fair_decimal=round(1 / p["prob"], 3),
                         stake=STAKE, odds_source=ODDS_LABEL,
                         desc=" + ".join(l["desc"] for l in p["legs"]),
                         legs=json.dumps(p["legs"])))
    if rows:
        pd.DataFrame(rows).to_csv(PAPER_LOG, mode="a", header=not PAPER_LOG.exists(), index=False)
    return len(rows)


def grade_leg(leg: dict, games: pd.DataFrame, box: pd.DataFrame) -> str:
    """Returns 'win', 'loss', 'void' (player didn't play) or 'pending'."""
    g = games[games.game_id == leg["game_id"]]
    if g.empty or not bool(g.completed.iloc[0]):
        return "pending"
    g = g.iloc[0]
    if leg["type"] == "ml":
        winner = g.home_abbr if g.home_score > g.away_score else g.away_abbr
        return "win" if winner == leg["side"] else "loss"
    b = box[(box.game_id == leg["game_id"]) & (box.athlete_id == leg["athlete_id"])]
    if b.empty or bool(b.did_not_play.iloc[0]) or not (b.minutes.iloc[0] > 0):
        return "void"
    val = float(b[leg["stat"]].iloc[0])
    hit = val > leg["line"] if leg["side"] == "over" else val < leg["line"]
    return "win" if hit else "loss"


def settle(log: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Grades a pick log. Void legs drop out of a parlay; an all-void pick refunds."""
    out = []
    for r in log.itertuples(index=False):
        legs = json.loads(r.legs)
        res = [grade_leg(l, games, box) for l in legs]
        live = [(l, x) for l, x in zip(legs, res) if x != "void"]
        if any(x == "pending" for _, x in live):
            status, pnl = "pending", 0.0
        elif not live:
            status, pnl = "void", 0.0
        elif any(x == "loss" for _, x in live):
            status, pnl = "loss", -r.stake
        else:
            p = float(np.prod([l["prob"] for l, _ in live]))
            status, pnl = "win", r.stake * (1 / p - 1)
        out.append(dict(r._asdict(), status=status, pnl=round(pnl, 2), leg_results=res))
    return pd.DataFrame(out)


def summarize(s: pd.DataFrame) -> pd.DataFrame:
    d = s[s.status.isin(["win", "loss"])]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("kind").agg(picks=("status", "size"), wins=("status", lambda x: (x == "win").sum()),
                              staked=("stake", "sum"), pnl=("pnl", "sum"),
                              avg_prob=("prob", "mean")).reset_index()
    tot = pd.DataFrame([dict(kind="All", picks=len(d), wins=(d.status == "win").sum(),
                             staked=d.stake.sum(), pnl=d.pnl.sum(), avg_prob=d.prob.mean())])
    g = pd.concat([g, tot], ignore_index=True)
    g["hit_rate"] = g.wins / g.picks
    g["roi"] = g.pnl / g.staked
    return g


def retro(game_preds: pd.DataFrame, prop_preds: pd.DataFrame, seasons) -> pd.DataFrame:
    """Applies the same daily rules to past games (walk-forward predictions).

    Retroactive and clearly labeled as such; the forward log is the real test.
    """
    rows = []
    gp = game_preds[game_preds.test_season.isin(seasons)].copy()
    gp["slate"] = pd.to_datetime(gp.start_utc).dt.tz_convert("America/New_York").dt.date
    pp = prop_preds[prop_preds.test_season.isin(seasons)]
    pp = pp.rename(columns={"team_abbr": "team_abbr"})
    pp_by_game = dict(tuple(pp.groupby("game_id")))
    for day, g in gp.groupby("slate"):
        ids = g.game_id.tolist()
        dpp = pd.concat([pp_by_game[i] for i in ids if i in pp_by_game]) if any(
            i in pp_by_game for i in ids) else pd.DataFrame()
        if dpp.empty:
            continue
        for p in make_picks(g, dpp):
            ok = True; probs = []
            for l in p["legs"]:
                if l["type"] == "ml":
                    row = g[g.game_id == l["game_id"]].iloc[0]
                    winner = row.home_abbr if row.home_win == 1 else row.away_abbr
                    ok &= winner == l["side"]
                else:
                    b = dpp[(dpp.game_id == l["game_id"]) & (dpp.athlete_id == l["athlete_id"])].iloc[0]
                    v = b[l["stat"]]
                    ok &= (v > l["line"]) if l["side"] == "over" else (v < l["line"])
                probs.append(l["prob"])
            pr = float(np.prod(probs))
            rows.append(dict(slate_date=str(day), kind=p["kind"], prob=pr, stake=STAKE,
                             desc=" + ".join(l["desc"] for l in p["legs"]),
                             status="win" if ok else "loss",
                             pnl=STAKE * (1 / pr - 1) if ok else -STAKE,
                             season=int(g.season.iloc[0])))
    return pd.DataFrame(rows)
