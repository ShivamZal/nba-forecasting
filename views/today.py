import pandas as pd
import streamlit as st

from nbaf.brief import short_brief
from nbaf.paper import summarize
from nbaf.ui import ET, chip, et_time, footer, header, load, pct0, prob_bar

header("Today in the NBA", "Win chances for every game, the model's 3 daily picks, and how they're doing.")

up = load("upcoming")
pp = load("props_upcoming")
picks = load("paper_settled")
retro = load("paper_retro")

# ---------- today's 3 picks
st.subheader("Today's 3 picks")
st.caption("Paper picks only: a pretend $10 on each, priced at the model's own fair odds. No real money.")
if picks.empty:
    st.info("No picks logged yet today.")
else:
    latest = picks[picks.slate_date == picks.slate_date.max()]
    cols = st.columns(3)
    for c, r in zip(cols, latest.itertuples()):
        with c.container(border=True):
            status = {"win": ("Won", "win"), "loss": ("Lost", "loss")}.get(r.status, ("Pending", ""))
            st.markdown(f'<div class="pick-kind">{r.kind}</div>'
                        f'<div class="pick-desc">{r.desc}</div>'
                        f'{chip(f"Model chance {pct0(r.prob)}")}{chip(status[0], status[1])}',
                        unsafe_allow_html=True)

fwd = summarize(picks) if not picks.empty else pd.DataFrame()
rs = summarize(retro) if not retro.empty else pd.DataFrame()
c = st.columns(3)
if fwd.empty:
    c[0].metric("Live record", "0-0", help="Graded once tonight's games are final.")
    c[1].metric("Live profit", "$0.00")
else:
    a = fwd[fwd.kind == "All"].iloc[0]
    c[0].metric("Live record", f"{a.wins}-{a.picks - a.wins}")
    c[1].metric("Live profit", f"${a.pnl:+,.2f}")
if not rs.empty:
    a = rs[rs.kind == "All"].iloc[0]
    c[2].metric("Same rules on past games", f"{a.wins}-{a.picks - a.wins} ({a.hit_rate:.0%})",
                f"{a.roi:+.1%} return", help="Retro test over the last two seasons, details on Picks tracker.")

# ---------- games
st.subheader("Games")
if up.empty:
    st.info("No games in the next 48 hours.")
else:
    up = up.sort_values("start_utc").copy()
    up["day"] = pd.to_datetime(up.start_utc).dt.tz_convert(ET).dt.strftime("%A, %b %-d")
    for day, games in up.groupby("day", sort=False):
        st.markdown(f"**{day}**")
        cols = st.columns(2)
        for i, g in enumerate(games.itertuples(index=False)):
            g = pd.Series(g._asdict())
            with cols[i % 2].container(border=True):
                st.markdown(f"**{g.away_abbr} @ {g.home_abbr}** "
                            f'<span class="muted">· {et_time(g.start_utc)} ET</span>',
                            unsafe_allow_html=True)
                st.markdown(prob_bar(g.away_abbr, g.home_abbr, g.model_prob), unsafe_allow_html=True)
                st.caption(short_brief(g))
                with st.expander("Details"):
                    t = pd.DataFrame({
                        "": ["Net rating (season)", "Net rating (last 10)", "Days of rest", "Back-to-back"],
                        g.away_abbr: [f"{g.away_ortg - g.away_drtg:+.1f}", f"{g.away_net_form:+.1f}",
                                      str(int(g.away_rest)), "Yes" if g.away_b2b else "No"],
                        g.home_abbr: [f"{g.home_ortg - g.home_drtg:+.1f}", f"{g.home_net_form:+.1f}",
                                      str(int(g.home_rest)), "Yes" if g.home_b2b else "No"]})
                    st.dataframe(t, hide_index=True, width="stretch")
                    st.caption("Net rating = points scored minus allowed per 100 possessions.")
                    if not pp.empty:
                        d = pp[(pp.game_id == g.game_id) & (pp.min_season >= 20)]
                        d = d.sort_values("pts_p50", ascending=False).groupby("team_abbr").head(3)
                        if not d.empty:
                            st.markdown("**Players to watch** (projected points, likely range)")
                            st.dataframe(pd.DataFrame({
                                "Player": d.player + " (" + d.team_abbr + ")",
                                "Pts": d.pts_p50.round(1),
                                "Range": d.pts_p10.round().astype(int).astype(str) + "-"
                                + d.pts_p90.round().astype(int).astype(str),
                                "Reb": d.reb_p50.round(1), "Ast": d.ast_p50.round(1)}),
                                hide_index=True, width="stretch")
                    st.caption("Injuries aren't shown: no free, reliable injury feed is available.")

footer()
