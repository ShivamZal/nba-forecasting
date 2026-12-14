import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf import paper  # noqa: E402
from nbaf.data import query  # noqa: E402
from nbaf.ui import footer, header, load, pct, season_label  # noqa: E402

header("Paper-trading forward test",
       "Three simulated $10 picks a day, logged before tip-off. No real money.")

st.info(
    "**How to read this.** Each day the model makes three simulated picks: its most confident "
    "moneyline, its most confident player over/under, and a two-leg mixed parlay of the two "
    "(the prop leg comes from a different game). **No free sportsbook odds are available**, so "
    "payouts use the model's own fair odds with no vig, and the prop line is a *reference line* "
    "equal to the player's season-to-date average rounded to .5, not a sportsbook line. "
    "With fair odds, a perfectly calibrated model breaks even, so the P&L here measures "
    "calibration on the model's most confident calls: losses mean it was over-confident.")


def show_summary(summ: pd.DataFrame):
    if summ.empty:
        st.caption("Nothing graded yet.")
        return
    t = summ.rename(columns={"kind": "Pick type", "picks": "Picks", "wins": "Hits",
                             "hit_rate": "Hit rate", "avg_prob": "Avg model prob",
                             "staked": "Staked", "pnl": "P&L", "roi": "ROI"})
    st.dataframe(t[["Pick type", "Picks", "Hits", "Hit rate", "Avg model prob", "Staked", "P&L",
                    "ROI"]].style.format({"Hit rate": "{:.1%}", "Avg model prob": "{:.1%}",
                                          "Staked": "${:,.0f}", "P&L": "${:+,.2f}",
                                          "ROI": "{:+.1%}"}),
                 hide_index=True, width="stretch")


def pnl_chart(d: pd.DataFrame):
    d = d[d.status.isin(["win", "loss"])].sort_values("slate_date").copy()
    if d.empty:
        return
    daily = d.groupby(["slate_date", "kind"]).pnl.sum().unstack(fill_value=0).cumsum()
    daily["All picks"] = daily.sum(axis=1)
    fig = px.line(daily.reset_index().melt(id_vars="slate_date", value_name="P&L"),
                  x="slate_date", y="P&L", color="kind",
                  labels={"slate_date": "", "kind": ""}, title="Cumulative simulated P&L ($)")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, width="stretch")


tab1, tab2 = st.tabs(["Forward log (live from Dec 14, 2026)", "Retro test (same rules, past games)"])

with tab1:
    if not paper.PAPER_LOG.exists():
        st.caption("No picks logged yet.")
    else:
        log = pd.read_csv(paper.PAPER_LOG)
        games = query("SELECT game_id, completed, home_abbr, away_abbr, home_score, away_score FROM games")
        box = query("SELECT game_id, athlete_id, did_not_play, minutes, pts, reb, ast FROM player_games")
        s = paper.settle(log, games, box)
        done = s[s.status.isin(["win", "loss"])]
        c = st.columns(4)
        c[0].metric("Picks logged", len(s))
        c[1].metric("Graded", len(done))
        c[2].metric("Hit rate", pct((done.status == "win").mean()) if len(done) else "pending")
        c[3].metric("P&L / ROI", f"${done.pnl.sum():+.2f} / {done.pnl.sum() / max(done.stake.sum(), 1):+.1%}"
                    if len(done) else "pending")
        show_summary(paper.summarize(s))
        pnl_chart(s)
        v = s.sort_values(["slate_date", "kind"], ascending=[False, True]).copy()
        v["Logged (ET)"] = pd.to_datetime(v.logged_utc).dt.tz_convert("America/New_York").dt.strftime("%b %d %-I:%M %p")
        v["First tip (ET)"] = pd.to_datetime(v.first_tip_utc).dt.tz_convert("America/New_York").dt.strftime("%b %d %-I:%M %p")
        v["Fair odds"] = v.prob.map(paper.american)
        st.dataframe(v[["slate_date", "kind", "desc", "prob", "Fair odds", "Logged (ET)",
                        "First tip (ET)", "status", "pnl"]].rename(columns={
            "slate_date": "Slate", "kind": "Type", "desc": "Pick", "prob": "Model prob",
            "status": "Result", "pnl": "P&L ($)"}).style.format({"Model prob": "{:.1%}",
                                                                 "P&L ($)": "{:+.2f}"}),
                     hide_index=True, width="stretch")
        st.caption("Log file: data/logs/paper_picks.csv (append-only). A pick is never written "
                   "after its first game tips off. A prop on a player who doesn't play is void "
                   "(stake returned, or the leg drops out of the parlay).")

with tab2:
    r = load("paper_retro")
    if r.empty:
        st.caption("No retro results yet.")
    else:
        st.caption("Retroactive: the same daily rules applied to every past slate using "
                   "walk-forward predictions (models trained only on earlier seasons). Prop "
                   "candidates here are limited to players who ended up playing, which a live "
                   "log can't know, so treat this as a rough guide.")
        seasons = sorted(r.season.unique())
        sel = st.multiselect("Seasons", seasons, default=seasons, format_func=season_label)
        rr = r[r.season.isin(sel)]
        show_summary(paper.summarize(rr))
        pnl_chart(rr)

footer()
