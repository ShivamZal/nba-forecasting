"""NBA Probabilistic Forecasting: Streamlit entry point (top navigation)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="NBA Forecasting", page_icon="🏀", layout="wide")

V = Path(__file__).resolve().parent / "views"
nav = st.navigation([
    st.Page(V / "today.py", title="Today", icon=":material/sports_basketball:", default=True),
    st.Page(V / "deep_stats.py", title="Deep stats", icon=":material/query_stats:"),
    st.Page(V / "playoff_race.py", title="Playoff race", icon=":material/emoji_events:"),
    st.Page(V / "picks.py", title="Picks tracker", icon=":material/fact_check:"),
    st.Page(V / "model_performance.py", title="Model performance", icon=":material/insights:"),
], position="top")
nav.run()
