import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from nbaf.features import ELO_CARRY, ELO_HCA, ELO_K, FEATURES  # noqa: E402
from nbaf.model import calibration_table  # noqa: E402
from nbaf.ui import footer, header, load, season_label  # noqa: E402

header("Win-probability model", "Season-by-season walk-forward backtest")

summary = load("backtest_summary")
preds = load("backtest_preds")
coefs = load("coefficients")

st.markdown(f"""
**Approach.** A logistic regression on pregame features, compared with an Elo-only model and a
naive baseline that always gives the home team its historical win rate.

- **Elo rating** with margin-of-victory updates (K={ELO_K:g}, home court {ELO_HCA:g} Elo points,
  {int(ELO_CARRY*100)}% carried into the next season).
- **Net rating** (points per 100 possessions, scored minus allowed) for the season so far and
  the last 10 games, shrunk toward zero early in the season.
- **Rest**: days since each team's last game, and back-to-back flags.

**Backtest.** For each season S, the model is trained only on seasons before S and then scored
on every game of S, playoffs and play-in included. 2022-23 is used only to warm up the ratings.
The 2026-27 row covers games played so far.
""")

if summary.empty:
    st.warning("No backtest output yet. Run scripts/refresh.py.")
    st.stop()

s = summary.copy()
s["Season"] = s.season.map(season_label)
show = s[["Season", "model", "games", "accuracy", "brier", "log_loss"]].rename(
    columns={"model": "Model", "games": "Games", "accuracy": "Accuracy",
             "brier": "Brier (lower is better)", "log_loss": "Log loss (lower is better)"})
st.dataframe(show.style.format({"Accuracy": "{:.1%}", "Brier (lower is better)": "{:.4f}",
                                "Log loss (lower is better)": "{:.4f}"}),
             hide_index=True, width="stretch")

c1, c2 = st.columns(2)
with c1:
    fig = px.bar(s, x="Season", y="brier", color="model", barmode="group",
                 labels={"brier": "Brier score", "model": ""}, title="Brier score by season")
    fig.update_yaxes(range=[0.18, 0.26])
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.bar(s, x="Season", y="log_loss", color="model", barmode="group",
                 labels={"log_loss": "Log loss", "model": ""}, title="Log loss by season")
    fig.update_yaxes(range=[0.55, 0.72])
    st.plotly_chart(fig, width="stretch")

st.subheader("Calibration")
st.caption("When the model says 70%, does the home team win about 70% of the time? "
           "Points on the diagonal mean well calibrated. Marker size shows how many games.")
seasons = sorted(preds.test_season.unique())
pick = st.multiselect("Seasons", seasons, default=seasons, format_func=season_label)
d = preds[preds.test_season.isin(pick)]
if not d.empty:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(dash="dash", color="gray")))
    for col, name in [("model_prob", "Model"), ("elo_prob", "Elo only")]:
        t = calibration_table(d, col)
        fig.add_trace(go.Scatter(x=t.pred, y=t.actual, mode="lines+markers", name=name,
                                 marker=dict(size=6 + 20 * t.games / t.games.max()),
                                 customdata=t[["games"]],
                                 hovertemplate="predicted %{x:.1%}<br>actual %{y:.1%}<br>"
                                               "%{customdata[0]} games<extra></extra>"))
    fig.update_layout(xaxis_title="Predicted home win probability",
                      yaxis_title="Actual home win rate", height=480,
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Calibration table"):
        st.dataframe(calibration_table(d).style.format({"pred": "{:.1%}", "actual": "{:.1%}"}),
                     hide_index=True)

if not coefs.empty:
    st.subheader("What drives the current model")
    st.caption("Standardized logistic-regression coefficients, model trained on all completed "
               "games since 2023-24. Positive favors the home team.")
    fig = px.bar(coefs.sort_values("coef_std"), x="coef_std", y="feature", orientation="h",
                 labels={"coef_std": "Coefficient (per 1 std dev)", "feature": ""})
    st.plotly_chart(fig, width="stretch")
    st.caption("Home court shows a small coefficient because it is almost always 1; "
               "the home edge sits in the intercept and in Elo.")

footer()
