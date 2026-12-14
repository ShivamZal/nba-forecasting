import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf.ui import footer, header, load, pct, season_label  # noqa: E402

header("NBA Probabilistic Forecasting",
       "Pregame win probabilities, backtested by season and tracked forward.")

summary = load("backtest_summary")
upcoming = load("upcoming")

st.markdown(
    "This app forecasts NBA games as **probabilities**, then grades itself with "
    "proper scoring rules (Brier score, log loss) and calibration. Every input is "
    "pregame information: ratings and rest are computed only from games that were "
    "final before tip-off."
)

if not summary.empty:
    m = summary[summary.model == "Model (logistic)"].sort_values("season")
    cols = st.columns(len(m))
    for c, r in zip(cols, m.itertuples()):
        c.metric(f"{season_label(r.season)} accuracy", pct(r.accuracy),
                 help=f"{r.games} games, out of sample")
        c.caption(f"Brier {r.brier:.3f} · log loss {r.log_loss:.3f}")

st.subheader("Upcoming games")
if upcoming.empty:
    st.info("No games in the next 48 hours.")
else:
    u = upcoming.sort_values("start_utc").copy()
    u["Tip-off (ET)"] = pd.to_datetime(u.start_utc).dt.tz_convert("America/New_York").dt.strftime("%a %b %d, %-I:%M %p")
    u["Matchup"] = u.away_abbr + " @ " + u.home_abbr
    u["Home win prob"] = u.model_prob.map(pct)
    u["Model pick"] = u.apply(lambda r: r.home_abbr if r.model_prob >= .5 else r.away_abbr, axis=1)
    u["Pick prob"] = u.model_prob.map(lambda p: pct(max(p, 1 - p)))
    st.dataframe(u[["Tip-off (ET)", "Matchup", "Home win prob", "Model pick", "Pick prob"]],
                 hide_index=True, width="stretch")

st.markdown("Use the pages in the sidebar for the backtest, the accuracy tracker and more.")
footer()
