import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf.config import CURRENT_SEASON  # noqa: E402
from nbaf.simulate import TEAM_SD  # noqa: E402
from nbaf.ui import footer, header, load, season_label  # noqa: E402

header("Playoff picture", f"{season_label(CURRENT_SEASON)} standings and 10,000 simulated seasons")

stand = load("standings")
summ = load("sim_summary")
seeds = load("sim_seeds")

st.markdown(f"""
Each simulation plays out every remaining regular-season game using the model's pregame
probability, with an extra random shift in each team's strength per run (sd {TEAM_SD} on the
log-odds scale) so the odds reflect uncertainty about how good teams really are. Seeds 7 to 10
go through a simulated play-in. **Ties are broken at random**, a simplification of the NBA's
tiebreak rules, and the NBA Cup final is left out of the standings, as the league does.
""")

if summ.empty:
    st.warning("No simulation output yet. Run scripts/refresh.py.")
    st.stop()

conf = st.radio("Conference", ["East", "West"], horizontal=True)

c1, c2 = st.columns([2, 3])
with c1:
    st.subheader("Standings")
    s = stand[stand.conf == conf][["rank", "team", "w", "l", "pct", "gb", "diff_pg"]]
    s.columns = ["#", "Team", "W", "L", "Pct", "GB", "Point diff / game"]
    st.dataframe(s.style.format({"Pct": "{:.3f}", "GB": "{:.1f}", "Point diff / game": "{:+.1f}"}),
                 hide_index=True, width="stretch", height=565)
with c2:
    st.subheader("Simulated odds")
    m = summ[summ.conf == conf].copy()
    m["Record"] = m.w.astype(int).astype(str) + "-" + m.l.astype(int).astype(str)
    m["Projected wins (80% range)"] = (m.proj_w.round(1).astype(str) + "  ("
                                       + m.proj_w_p10.astype(int).astype(str) + "-"
                                       + m.proj_w_p90.astype(int).astype(str) + ")")
    out = m[["team", "Record", "Projected wins (80% range)", "make_playoffs", "top6", "playin",
             "top_seed", "lottery"]].rename(columns={
        "team": "Team", "make_playoffs": "Make playoffs", "top6": "Top 6 (no play-in)",
        "playin": "Play-in (7-10)", "top_seed": "No. 1 seed", "lottery": "Miss (11-15)"})
    pc = ["Make playoffs", "Top 6 (no play-in)", "Play-in (7-10)", "No. 1 seed", "Miss (11-15)"]
    out[pc] = out[pc] * 100
    cfg = {c: st.column_config.NumberColumn(c, format="%.1f%%") for c in pc}
    cfg["Make playoffs"] = st.column_config.ProgressColumn(
        "Make playoffs", format="%.1f%%", min_value=0, max_value=100)
    st.dataframe(out, column_config=cfg, hide_index=True, width="stretch", height=565)

st.subheader("Seed distribution")
sd = seeds[seeds.team.isin(summ[summ.conf == conf].team)]
order = summ[summ.conf == conf].sort_values("proj_w", ascending=False).team.tolist()
piv = sd.pivot(index="team", columns="seed", values="prob").loc[order]
fig = px.imshow(piv, text_auto=".0%", aspect="auto", color_continuous_scale="Blues",
                labels=dict(x="Seed", y="", color="Probability"))
fig.update_traces(texttemplate="%{z:.0%}")
fig.update_layout(height=520, coloraxis_showscale=False)
fig.update_xaxes(dtick=1, side="top")
st.plotly_chart(fig, width="stretch")
st.caption("Cells under 0.5% show as 0%.")
footer()
