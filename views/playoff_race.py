import pandas as pd
import plotly.express as px
import streamlit as st

from nbaf.config import CURRENT_SEASON
from nbaf.ui import footer, header, load, season_label

header("Playoff race", f"{season_label(CURRENT_SEASON)}: each team's chance, from 10,000 simulated seasons.")

stand = load("standings")
summ = load("sim_summary")
seeds = load("sim_seeds")
if summ.empty:
    st.warning("No simulation output yet. Run scripts/refresh.py.")
    st.stop()

conf = st.segmented_control("Conference", ["East", "West"], default="East") or "East"
m = summ[summ.conf == conf].merge(stand[["team", "rank"]], on="team").sort_values("rank")
out = {
    "Seed": m["rank"], "Team": m.name,
    "Record": m.w.astype(int).astype(str) + "-" + m.l.astype(int).astype(str),
    "Playoff chance": m.make_playoffs * 100,
    "Play-in chance": m.playin * 100,
    "Projected wins": m.proj_w.round(0).astype(int),
}
t = pd.DataFrame(out)
st.dataframe(t, hide_index=True, width="stretch", height=565, column_config={
    "Playoff chance": st.column_config.ProgressColumn(
        "Playoff chance", help="Top 6, or top 10 and then win the play-in",
        format="%.0f%%", min_value=0, max_value=100),
    "Play-in chance": st.column_config.NumberColumn("Play-in chance", format="%.0f%%",
                                                     help="Finish 7th to 10th"),
})
st.caption("Seeds 1-6 go straight to the playoffs, 7-10 play in, 11-15 are out. "
           "The seed column is today's standings; ties are broken at random in the simulation.")

with st.expander("Seed odds for every team"):
    sd = seeds[seeds.team.isin(m.team)]
    order = m.sort_values("proj_w", ascending=False).team.tolist()
    piv = sd.pivot(index="team", columns="seed", values="prob").loc[order]
    fig = px.imshow(piv, text_auto=".0%", aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="Seed", y="", color="Chance"))
    fig.update_traces(texttemplate="%{z:.0%}")
    fig.update_layout(height=520, coloraxis_showscale=False, margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(dtick=1, side="top")
    st.plotly_chart(fig, width="stretch")

with st.expander("How the simulation works"):
    st.markdown("Every remaining game is played 10,000 times using the model's win chance, with a "
                "random bump to each team's strength in every run so the odds allow for how unsure "
                "we are about who's really good. Seeds 7 to 10 play a simulated play-in. The NBA Cup "
                "final doesn't count toward the standings, as in the real league.")
footer()
