import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nbaf.config import CURRENT_SEASON
from nbaf.logs import summarize
from nbaf.ui import footer, header, load

header("Deep stats", "How a player or team has really played lately, straight from the box scores.")

pl = load("player_logs")
tl = load("team_logs")
pp = load("props_upcoming")
if pl.empty or tl.empty:
    st.warning("Game logs aren't built yet. Run scripts/refresh.py.")
    st.stop()

view = st.segmented_control("Look at", ["Players", "Teams"], default="Players")

f1, f2, f3 = st.columns([1.2, 1, 1])
n = f1.segmented_control("Games", [5, 10, 20], default=10, format_func=lambda x: f"Last {x}")
where = f2.segmented_control("Where", ["All", "Home", "Away"], default="All")


def window(d: pd.DataFrame, opp: str) -> pd.DataFrame:
    if where in ("Home", "Away"):
        d = d[d.home_away == where.lower()]
    if opp != "Any opponent":
        d = d[d.opp == opp]
    return d.sort_values("game_date").tail(n or 10)


def trend(d, col, label, avg_label, extra=None):
    x = d.game_date.dt.strftime("%b %d") + np.where(d.home_away == "home", " vs ", " @ ") + d.opp
    fig = go.Figure()
    fig.add_bar(x=x, y=d[col], name=label, marker_color=np.where(d.result == "W", "#1d428a", "#9aa5b8"),
                hovertemplate="%{x}<br>" + label + ": %{y:.1f}<extra></extra>")
    if extra is not None:
        fig.add_scatter(x=x, y=d[extra[0]], name=extra[1], mode="lines+markers", line=dict(color="#c8102e"))
    fig.add_hline(y=d[col].mean(), line_dash="dot", annotation_text=f"{avg_label} {d[col].mean():.1f}")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), showlegend=extra is not None,
                      legend=dict(orientation="h", y=1.15), xaxis_type="category")
    st.plotly_chart(fig, width="stretch")
    st.caption("Dark bars are wins, light bars are losses.")


def fmt_pct(x):
    return "-" if pd.isna(x) else f"{x:.1%}"


if view == "Players":
    cur = pl[pl.season == CURRENT_SEASON]
    latest = pl.sort_values("game_date").groupby("athlete_id").tail(1)
    ppg = cur.groupby("athlete_id").pts.mean()
    latest = latest.assign(ppg=latest.athlete_id.map(ppg).fillna(0)).sort_values("ppg", ascending=False)
    options = latest.athlete_id.tolist()
    names = dict(zip(latest.athlete_id, latest.player + " (" + latest.team + ")"))
    pid = st.selectbox("Player", options, format_func=names.get, index=0,
                       help="Type to search. Sorted by points per game this season.")
    d_all = pl[pl.athlete_id == pid]
    opp = f3.selectbox("Opponent", ["Any opponent"] + sorted(d_all.opp.unique()))
    d = window(d_all, opp)
    if d.empty:
        st.info("No games match these filters.")
        st.stop()
    s = summarize(d, ["pts", "reb", "ast", "min", "fg3m"])
    season = summarize(cur[cur.athlete_id == pid], ["pts", "reb", "ast", "min"])
    st.markdown(f"**{len(d)} games**, {d.game_date.min():%b %d, %Y} to {d.game_date.max():%b %d, %Y}")
    m = st.columns(5)
    for c, (k, lab) in zip(m, [("pts", "Points"), ("reb", "Rebounds"), ("ast", "Assists"), ("min", "Minutes")]):
        delta = f"{s[k] - season[k]:+.1f} vs season" if k in season else None
        c.metric(lab, f"{s[k]:.1f}", delta)
    m[4].metric("FG%", fmt_pct(s.get("fg_pct")), f"3PT {fmt_pct(s.get('fg3_pct'))}", delta_color="off")

    nxt = pp[pp.athlete_id == pid] if not pp.empty else pd.DataFrame()
    if not nxt.empty:
        r = nxt.iloc[0]
        st.info(f"**Next game** {'vs' if r.home_away == 'home' else '@'} {r.opp_abbr}: projected "
                f"{r.pts_p50:.1f} pts ({r.pts_p10:.0f}-{r.pts_p90:.0f}), {r.reb_p50:.1f} reb, "
                f"{r.ast_p50:.1f} ast. The range covers about 80% of outcomes.")

    stat = st.segmented_control("Chart", ["Points", "Rebounds", "Assists", "Minutes", "FG%"], default="Points")
    col = {"Points": "pts", "Rebounds": "reb", "Assists": "ast", "Minutes": "min", "FG%": "fg_pct"}[stat or "Points"]
    d = d.assign(fg_pct=np.where(d.fga > 0, 100 * d.fgm / d.fga.where(d.fga > 0, 1), np.nan))
    trend(d, col, stat or "Points", "Avg")

    st.markdown("**Game log**")
    log = pd.DataFrame({
        "Date": d.game_date.dt.strftime("%b %d, %Y"),
        "Opp": np.where(d.home_away == "home", "vs ", "@ ") + d.opp,
        "Result": d.result + " " + d.score, "Min": d["min"].astype(int),
        "Pts": d.pts.astype(int), "Reb": d.reb.astype(int), "Ast": d.ast.astype(int),
        "FG": d.fgm.astype(int).astype(str) + "/" + d.fga.astype(int).astype(str),
        "3PT": d.fg3m.astype(int).astype(str) + "/" + d.fg3a.astype(int).astype(str),
        "FT": d.ftm.astype(int).astype(str) + "/" + d.fta.astype(int).astype(str),
        "Stl": d.stl.astype(int), "Blk": d.blk.astype(int), "TO": d.tov.astype(int),
        "+/-": d.plus_minus.astype(int)}).iloc[::-1]
    st.dataframe(log, hide_index=True, width="stretch")
else:
    teams = sorted(tl.team.unique())
    team = st.selectbox("Team", teams, index=teams.index("BOS") if "BOS" in teams else 0)
    d_all = tl[tl.team == team]
    opp = f3.selectbox("Opponent", ["Any opponent"] + sorted(d_all.opp.unique()))
    d = window(d_all, opp)
    if d.empty:
        st.info("No games match these filters.")
        st.stop()
    s = summarize(d, ["pts", "opp_pts", "net", "pace", "ortg", "drtg"])
    season = summarize(tl[(tl.team == team) & (tl.season == CURRENT_SEASON)], ["pts", "opp_pts", "net", "pace"])
    w = int((d.result == "W").sum())
    st.markdown(f"**{len(d)} games**, {d.game_date.min():%b %d, %Y} to {d.game_date.max():%b %d, %Y}")
    m = st.columns(5)
    m[0].metric("Record", f"{w}-{len(d) - w}")
    m[1].metric("Points for", f"{s['pts']:.1f}", f"{s['pts'] - season['pts']:+.1f} vs season")
    m[2].metric("Points against", f"{s['opp_pts']:.1f}", f"{s['opp_pts'] - season['opp_pts']:+.1f} vs season",
                delta_color="inverse")
    m[3].metric("Net rating", f"{s['net']:+.1f}", f"{s['net'] - season['net']:+.1f} vs season")
    m[4].metric("Pace", f"{s['pace']:.1f}", "possessions/game", delta_color="off")

    stat = st.segmented_control("Chart", ["Points for vs against", "Net rating", "Pace"],
                                default="Points for vs against")
    if stat == "Net rating":
        trend(d, "net", "Net rating", "Avg")
    elif stat == "Pace":
        trend(d, "pace", "Pace", "Avg")
    else:
        trend(d, "pts", "Points for", "Avg scored", extra=("opp_pts", "Points against"))

    st.markdown("**Game log**")
    log = pd.DataFrame({
        "Date": d.game_date.dt.strftime("%b %d, %Y"),
        "Opp": np.where(d.home_away == "home", "vs ", "@ ") + d.opp,
        "Result": d.result + " " + d.pts.astype(int).astype(str) + "-" + d.opp_pts.astype(int).astype(str),
        "Net rtg": d.net.round(1), "Pace": d.pace.round(1),
        "FG%": (100 * d.fgm / d.fga).round(1), "3PT%": (100 * d.fg3m / d.fg3a).round(1),
        "Reb": d.reb.astype(int), "Ast": d.ast.astype(int), "TO": d.tov.astype(int)}).iloc[::-1]
    st.dataframe(log, hide_index=True, width="stretch")

st.caption(f"Last-N windows can reach back into last season. Shooting percentages come from "
           f"total makes over total attempts in the window.")
footer()
