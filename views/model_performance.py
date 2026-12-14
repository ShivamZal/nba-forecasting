import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nbaf.config import CURRENT_SEASON, LOG_DIR
from nbaf.model import calibration_table
from nbaf.ui import footer, header, load, pct, season_label

header("Model performance", "How good the forecasts have been, tested only on games the model hadn't seen.")

summary = load("backtest_summary")
preds = load("backtest_preds")
feats = load("features")
coefs = load("coefficients")
psum = load("props_backtest_summary")

tab1, tab2, tab3, tab4 = st.tabs(["Game winners", "This season", "Player projections", "How it works"])

with tab1:
    m = summary[summary.model == "Model (logistic)"].sort_values("season")
    c = st.columns(len(m))
    for col, r in zip(c, m.itertuples()):
        col.metric(f"{season_label(r.season)}", f"{r.accuracy:.1%} right",
                   f"{r.games} games", delta_color="off")
    st.caption("Each season is predicted by a model trained only on earlier seasons.")

    st.markdown("**Are the percentages honest?**")
    st.caption("When the model says 70%, the team should win about 70% of the time. "
               "Dots close to the dashed line mean the percentages can be trusted.")
    t = calibration_table(preds, "model_prob")
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="gray"))
    fig.add_scatter(x=t.pred, y=t.actual, mode="markers+lines", name="Model",
                    marker=dict(size=8 + 16 * t.games / t.games.max(), color="#1d428a"),
                    customdata=t[["games"]],
                    hovertemplate="said %{x:.0%}, happened %{y:.0%} (%{customdata[0]} games)<extra></extra>")
    fig.update_layout(height=400, xaxis_title="Model's home win chance", yaxis_title="How often home won",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", showlegend=False,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    with st.expander("Full scorecard vs simpler models"):
        s = summary.copy()
        s["Season"] = s.season.map(season_label)
        st.dataframe(pd.DataFrame({"Season": s.Season, "Model": s.model, "Games": s.games,
                                   "Accuracy": s.accuracy.map(pct),
                                   "Brier score": s.brier.map("{:.4f}".format),
                                   "Log loss": s.log_loss.map("{:.4f}".format)}),
                     hide_index=True, width="stretch")
        st.caption("Brier score and log loss grade the probabilities themselves; lower is better. "
                   "'Baseline' always gives the home team its usual win rate.")

with tab2:
    cur = preds[preds.test_season == CURRENT_SEASON].copy()
    if cur.empty:
        st.info("No completed games yet this season.")
    else:
        cur["correct"] = ((cur.model_prob >= .5) == (cur.home_win == 1)).astype(float)
        cur["week"] = pd.to_datetime(cur.game_date).dt.to_period("W-SUN").dt.start_time
        w = cur.groupby("week").agg(games=("correct", "size"), correct=("correct", "sum")).reset_index()
        w["week_acc"] = w.correct / w.games
        w["run_acc"] = w.correct.cumsum() / w.games.cumsum()
        c = st.columns(3)
        c[0].metric("Winners picked right", f"{int(w.correct.sum())} of {int(w.games.sum())}")
        c[1].metric("Season accuracy", pct(w.run_acc.iloc[-1]))
        c[2].metric("Last week", pct(w.week_acc.iloc[-1]), f"{int(w.games.iloc[-1])} games", delta_color="off")
        fig = go.Figure()
        fig.add_bar(x=w.week, y=w.week_acc, name="That week", marker_color="rgba(29,66,138,.35)")
        fig.add_scatter(x=w.week, y=w.run_acc, name="Season so far", mode="lines+markers",
                        line=dict(color="#1d428a", width=3))
        fig.add_hline(y=.5, line_dash="dot", annotation_text="coin flip")
        fig.update_layout(height=320, yaxis_tickformat=".0%", yaxis_range=[.3, .9],
                          legend=dict(orientation="h", y=1.15), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Live log**")
    st.caption("From Dec 14, 2026 every prediction is saved with a timestamp before tip-off and "
               "never edited, so the results can't be back-filled.")
    path = LOG_DIR / "predictions_log.csv"
    if path.exists():
        log = pd.read_csv(path).merge(feats[["game_id", "completed", "home_win"]], on="game_id", how="left")
        done = log[log.completed == True]  # noqa: E712
        log["Matchup"] = log.away_abbr + " @ " + log.home_abbr
        log["Tip-off (ET)"] = pd.to_datetime(log.start_utc).dt.tz_convert("America/New_York").dt.strftime("%b %d %-I:%M %p")
        log["Home win chance"] = log.home_win_prob.map(lambda x: f"{x:.0%}")
        log["Result"] = np.where(log.completed == True,  # noqa: E712
                                 np.where((log.home_win_prob >= .5) == (log.home_win == 1), "Hit", "Miss"),
                                 "Pending")
        st.caption(f"{len(log)} saved, {len(done)} graded.")
        st.dataframe(log.sort_values("start_utc", ascending=False)[
            ["Tip-off (ET)", "Matchup", "Home win chance", "pick", "Result"]].rename(columns={"pick": "Pick"}),
            hide_index=True, width="stretch")

with tab3:
    if psum.empty:
        st.info("No projection backtest yet.")
    else:
        p = psum.copy()
        p["Season"] = p.season.map(season_label)
        p["Stat"] = p.stat.astype(str)
        p["better"] = 1 - p.mae_model / p.mae_season_avg
        c = st.columns(3)
        last = p[p.season == p.season.max()]
        for col, r in zip(c, last.itertuples()):
            col.metric(f"{r.Stat}: typical miss", f"{r.mae_model:.1f}",
                       f"{r.better:.0%} closer than season average", delta_color="normal")
        st.caption(f"{season_label(int(p.season.max()))} so far. 'Typical miss' is the average gap "
                   "between projection and the real number.")
        fig = px.bar(p, x="Stat", y="coverage_80", color="Season", barmode="group",
                     labels={"coverage_80": "Inside the likely range"})
        fig.add_hline(y=.8, line_dash="dot", annotation_text="target 80%")
        fig.update_layout(height=300, yaxis_tickformat=".0%", yaxis_range=[.6, .9],
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Full table"):
            st.dataframe(pd.DataFrame({"Season": p.Season, "Stat": p.Stat, "Player-games": p.rows,
                                       "Model miss": p.mae_model.round(2),
                                       "Season-average miss": p.mae_season_avg.round(2),
                                       "Last-5 miss": p.mae_last5.round(2),
                                       "Inside 80% range": p.coverage_80.map(pct)}),
                         hide_index=True, width="stretch")

with tab4:
    st.markdown("""
**Game winners.** A logistic regression built on pregame information only:
- an **Elo rating** that moves after every game, more for bigger wins
- **net rating** (points scored minus allowed per 100 possessions), for the season and the last 10 games
- **rest**: days off and back-to-backs, plus home court

**Player projections.** A gradient-boosted model on each player's recent and season averages,
minutes, rest, home or away and the opponent's defense. Ranges come from how far past projections
missed, so they cover about 80% of real outcomes.

**Playoff odds.** 10,000 simulations of the rest of the season, with a simulated play-in.

**Daily picks.** The most confident moneyline, the most confident player over/under, and a
two-leg parlay of picks from different games, all at the model's fair odds.
""")
    if not coefs.empty:
        names = {"elo_diff": "Elo gap", "home_court": "Home court", "net_season_diff": "Season net rating gap",
                 "net_form_diff": "Last-10 net rating gap", "rest_diff": "Rest gap",
                 "home_b2b": "Home on back-to-back", "away_b2b": "Away on back-to-back"}
        c = coefs.assign(feature=coefs.feature.map(names).fillna(coefs.feature)).sort_values("coef_std")
        fig = px.bar(c, x="coef_std", y="feature", orientation="h",
                     labels={"coef_std": "Pull toward the home team", "feature": ""})
        fig.update_traces(marker_color="#1d428a")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("What moves the game model most. Home court looks small because it's almost "
                   "always on; its effect sits inside Elo and the model's baseline.")
footer()
