import pandas as pd
import plotly.express as px
import streamlit as st

from nbaf import paper
from nbaf.ui import ET, chip, footer, header, load, pct0, season_label

header("Picks tracker", "Three paper picks a day, a pretend $10 each, and how many hit.")

st.info("**No real money.** There's no free sportsbook odds feed, so each pick pays at the model's "
        "own fair odds, and prop lines are the player's season average rounded to the half point, "
        "not a sportsbook line. Picks are saved before the first game starts and never edited.")

s = load("paper_settled")
r = load("paper_retro")


def record(d):
    a = paper.summarize(d)
    if a.empty:
        return None
    return a.set_index("kind")


st.subheader("Live record")
rec = record(s) if not s.empty else None
c = st.columns(4)
for col, k in zip(c, ["Moneyline", "Player prop", "Mixed parlay", "All"]):
    if rec is not None and k in rec.index:
        x = rec.loc[k]
        col.metric(k if k != "All" else "All picks", f"{int(x.wins)}-{int(x.picks - x.wins)}",
                   f"${x.pnl:+,.2f}")
    else:
        col.metric(k if k != "All" else "All picks", "0-0", "first picks grade tonight", delta_color="off")

if not s.empty:
    st.markdown("**Pick history**")
    for slate, d in s.sort_values("slate_date", ascending=False).groupby("slate_date", sort=False):
        with st.container(border=True):
            logged = pd.to_datetime(d.logged_utc.iloc[0]).tz_convert(ET).strftime("%b %d, %-I:%M %p ET")
            st.markdown(f"**{pd.Timestamp(slate):%A, %b %-d}** "
                        f'<span class="muted">· saved {logged}</span>', unsafe_allow_html=True)
            for row in d.itertuples():
                label, kind = {"win": ("Won", "win"), "loss": ("Lost", "loss"),
                               "void": ("Void", "")}.get(row.status, ("Pending", ""))
                pnl = f" {row.pnl:+.2f}" if row.status in ("win", "loss") else ""
                st.markdown(f"{chip(row.kind)} {row.desc} · model chance {pct0(row.prob)} "
                            f"{chip(label + pnl, kind)}", unsafe_allow_html=True)

st.subheader("Same rules on past games")
if r.empty:
    st.caption("No retro results yet.")
else:
    st.caption("The daily rules applied to every past day with predictions made before each game. "
               "A useful sanity check, not a live test.")
    rr = record(r)
    c = st.columns(4)
    for col, k in zip(c, ["Moneyline", "Player prop", "Mixed parlay", "All"]):
        x = rr.loc[k]
        col.metric(k if k != "All" else "All picks", f"{int(x.wins)}-{int(x.picks - x.wins)} ({x.hit_rate:.0%})",
                   f"{x.roi:+.1%} return")
    d = r[r.status.isin(["win", "loss"])].sort_values("slate_date")
    daily = d.groupby(["slate_date", "kind"]).pnl.sum().unstack(fill_value=0).cumsum().reset_index()
    fig = px.line(daily.melt(id_vars="slate_date", value_name="Profit ($)"), x="slate_date",
                  y="Profit ($)", color="kind", labels={"slate_date": "", "kind": ""})
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(height=340, legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    with st.expander("By season"):
        for sea, x in r.groupby("season"):
            a = paper.summarize(x)
            st.markdown(f"**{season_label(sea)}**")
            st.dataframe(pd.DataFrame({"Pick type": a.kind, "Record": a.wins.astype(str) + "-"
                                       + (a.picks - a.wins).astype(str), "Hit rate": a.hit_rate.map("{:.0%}".format),
                                       "Profit": a.pnl.map("${:+,.2f}".format), "Return": a.roi.map("{:+.1%}".format)}),
                         hide_index=True, width="stretch")
    st.caption("Why it loses a little even with high hit rates: the model is slightly over-confident "
               "on its most confident calls, and fair odds pay less on favorites.")
footer()
