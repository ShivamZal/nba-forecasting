import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf.brief import game_brief  # noqa: E402
from nbaf.ui import footer, header, load, pct  # noqa: E402

header("Matchups", "Pregame team efficiency, rest and model brief for upcoming games")

up = load("upcoming")
pp = load("props_upcoming")

if up.empty:
    st.info("No games in the next 48 hours.")
    st.stop()

up = up.sort_values("start_utc").copy()
up["label"] = (pd.to_datetime(up.start_utc).dt.tz_convert("America/New_York")
               .dt.strftime("%a %-I:%M %p ET") + "  ·  " + up.away_abbr + " @ " + up.home_abbr)
choice = st.selectbox("Game", up.label.tolist())
g = up[up.label == choice].iloc[0]

c = st.columns(3)
c[0].metric(f"{g.away_abbr} win prob", pct(1 - g.model_prob))
c[1].metric(f"{g.home_abbr} win prob", pct(g.model_prob))
c[2].metric("Venue", "Neutral site" if g.neutral_site else f"{g.home_abbr} home")

st.subheader("Matchup brief")
st.caption("Written by a fixed template from the model's numbers only; no outside facts.")
st.markdown(game_brief(g, pp[pp.game_id == g.game_id] if not pp.empty else None))

st.subheader("Team efficiency (season to date)")
st.caption("Points per 100 possessions from box-score possession estimates, lightly shrunk "
           "toward league average early in the season. Last-10 net rating is shrunk too.")
rows = []
for side in ("away", "home"):
    rows.append({"Team": g[f"{side}_abbr"], "Off rating": g[f"{side}_ortg"],
                 "Def rating": g[f"{side}_drtg"],
                 "Net rating": g[f"{side}_ortg"] - g[f"{side}_drtg"],
                 "Net, last 10": g[f"{side}_net_form"], "Pace": g[f"{side}_pace"],
                 "Elo": g[f"{side}_elo"], "Days rest": int(g[f"{side}_rest"]),
                 "Back-to-back": "Yes" if g[f"{side}_b2b"] else "No",
                 "Games played": int(g[f"{side}_gp"])})
t = pd.DataFrame(rows)
st.dataframe(t.style.format({"Off rating": "{:.1f}", "Def rating": "{:.1f}",
                             "Net rating": "{:+.1f}", "Net, last 10": "{:+.1f}",
                             "Pace": "{:.1f}", "Elo": "{:.0f}"}),
             hide_index=True, width="stretch")
st.caption("Days rest is capped at 5. Defensive rating: lower is better.")

fig = go.Figure()
for r in rows:
    fig.add_bar(name=r["Team"], x=["Off rating", "Def rating", "Pace"],
                y=[r["Off rating"], r["Def rating"], r["Pace"]])
fig.update_layout(barmode="group", height=320, yaxis_range=[90, 125])
st.plotly_chart(fig, width="stretch")

st.subheader("Injuries")
st.warning("Not shown: no free, reliable injury feed is reachable from this app's data "
           "source. Player projections below assume the player plays.")

if not pp.empty:
    st.subheader("Player projections for this game")
    d = pp[pp.game_id == g.game_id].sort_values(["team_abbr", "pts_p50"], ascending=[True, False])
    show = pd.DataFrame({"Player": d.player, "Team": d.team_abbr,
                         "Min (season)": d.min_season.round(1)})
    for s, n in [("pts", "Pts"), ("reb", "Reb"), ("ast", "Ast")]:
        show[n] = d[f"{s}_p50"].round(1)
        show[f"{n} 80% range"] = d[f"{s}_p10"].round(0).astype(int).astype(str) + "-" + \
            d[f"{s}_p90"].round(0).astype(int).astype(str)
    st.dataframe(show[show["Min (season)"] >= 12], hide_index=True, width="stretch")

footer()
