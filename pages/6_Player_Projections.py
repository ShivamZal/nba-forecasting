import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf.ui import footer, header, load, season_label  # noqa: E402

header("Player projections", "Points, rebounds and assists with 80% ranges")

pp = load("props_upcoming")
summ = load("props_backtest_summary")

st.markdown("""
Quantile gradient-boosting models predict the 10th, 50th and 90th percentile of each stat from
pregame inputs only: recent and season minutes, per-game and per-36 rates, last season's
averages, rest, home or away, and how much of that stat the opponent has allowed this season.
**No market lines are shown**: no free odds source is reachable here, so there is no edge or
vig-removed comparison. **No injury feed** either, so each projection assumes the player plays.
""")

if not pp.empty:
    st.subheader("Upcoming games")
    pp = pp.copy()
    pp["Game"] = pp.apply(lambda r: f"{r.team_abbr} vs {r.opp_abbr}" if r.home_away == "home"
                          else f"{r.team_abbr} @ {r.opp_abbr}", axis=1)
    stat = st.radio("Stat", ["Points", "Rebounds", "Assists"], horizontal=True)
    s = {"Points": "pts", "Rebounds": "reb", "Assists": "ast"}[stat]
    min_min = st.slider("Minimum season minutes per game", 0, 36, 20)
    d = pp[pp.min_season >= min_min].sort_values(f"{s}_p50", ascending=False)
    out = pd.DataFrame({"Player": d.player, "Game": d.Game, "Min": d.min_season.round(1),
                        "Season avg": d[f"{s}_season"].round(1), "Last 5": d[f"{s}_l5"].round(1),
                        "Projection": d[f"{s}_p50"].round(1), "Low (10%)": d[f"{s}_p10"].round(1),
                        "High (90%)": d[f"{s}_p90"].round(1)})
    st.dataframe(out, hide_index=True, width="stretch", height=480)

if not summ.empty:
    st.subheader("Backtest (walk-forward by season)")
    s2 = summ.copy()
    s2["Season"] = s2.season.map(season_label)
    t = s2[["Season", "stat", "rows", "mae_model", "mae_season_avg", "mae_last5", "coverage_80"]]
    t.columns = ["Season", "Stat", "Player-games", "MAE model", "MAE season avg",
                 "MAE last 5", "In 80% range"]
    st.dataframe(t.style.format({"MAE model": "{:.2f}", "MAE season avg": "{:.2f}",
                                 "MAE last 5": "{:.2f}", "In 80% range": "{:.1%}"}),
                 hide_index=True, width="stretch")
    st.caption("MAE = mean absolute error (lower is better). The 80% range should contain "
               "about 80% of outcomes; slightly higher means the ranges are a little wide.")
    m = s2.melt(id_vars=["Season", "stat"], value_vars=["mae_model", "mae_season_avg", "mae_last5"],
                var_name="method", value_name="MAE")
    m["method"] = m.method.map({"mae_model": "Model", "mae_season_avg": "Season average",
                                "mae_last5": "Last 5 games"})
    fig = px.bar(m, x="Season", y="MAE", color="method", barmode="group", facet_col="stat",
                 labels={"method": ""})
    fig.update_yaxes(matches=None, showticklabels=True)
    st.plotly_chart(fig, width="stretch")

footer()
