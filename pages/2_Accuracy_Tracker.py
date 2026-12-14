import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from nbaf.config import CURRENT_SEASON  # noqa: E402
from nbaf.pipeline import PRED_LOG  # noqa: E402
from nbaf.ui import footer, header, load, pct, season_label  # noqa: E402

header("Model accuracy tracker", f"{season_label(CURRENT_SEASON)} picks against actual results")

preds = load("backtest_preds")
feats = load("features")


def weekly(df: pd.DataFrame, prob: str) -> pd.DataFrame:
    d = df.copy()
    d["correct"] = ((d[prob] >= .5) == (d.home_win == 1)).astype(float)
    d["sq_err"] = (d[prob] - d.home_win) ** 2
    d["week"] = pd.to_datetime(d.game_date).dt.to_period("W-SUN").dt.start_time
    w = d.groupby("week").agg(games=("correct", "size"), correct=("correct", "sum"),
                              sq_err=("sq_err", "sum")).reset_index()
    w["week_acc"] = w.correct / w.games
    w["week_brier"] = w.sq_err / w.games
    w["run_acc"] = w.correct.cumsum() / w.games.cumsum()
    w["run_brier"] = w.sq_err.cumsum() / w.games.cumsum()
    return w


tab1, tab2 = st.tabs(["Season so far (walk-forward)", "Live log (timestamped before tip-off)"])

with tab1:
    st.caption("Each game is predicted with the same pregame information the model would have "
               "had that morning: ratings built only from earlier games, and a model trained "
               "only on earlier seasons. These were produced retroactively, so the live log "
               "tab is the stricter test.")
    cur = preds[preds.test_season == CURRENT_SEASON]
    if cur.empty:
        st.info("No completed games yet this season.")
    else:
        w = weekly(cur, "model_prob")
        c = st.columns(4)
        c[0].metric("Games graded", int(w.games.sum()))
        c[1].metric("Picks correct", f"{int(w.correct.sum())} ({pct(w.run_acc.iloc[-1])})")
        c[2].metric("Brier score", f"{w.run_brier.iloc[-1]:.3f}",
                    help="Mean squared error of the probability. 0.25 = coin flip.")
        c[3].metric("Last week", pct(w.week_acc.iloc[-1]),
                    help=f"{int(w.games.iloc[-1])} games in the week of "
                         f"{w.week.iloc[-1]:%b %d}")

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=w.week, y=w.week_acc, name="Weekly accuracy", opacity=.45,
                    customdata=w[["games"]], hovertemplate="%{y:.1%} of %{customdata[0]} games")
        fig.add_scatter(x=w.week, y=w.run_acc, name="Running accuracy", mode="lines+markers")
        fig.add_scatter(x=w.week, y=w.run_brier, name="Running Brier", mode="lines+markers",
                        line=dict(dash="dot"), secondary_y=True)
        fig.update_yaxes(title_text="Accuracy", tickformat=".0%", range=[0, 1], secondary_y=False)
        fig.update_yaxes(title_text="Brier score", range=[0.15, 0.30], secondary_y=True)
        fig.update_layout(height=420, xaxis_title="Week starting", legend_orientation="h")
        st.plotly_chart(fig, width="stretch")

        tbl = w.assign(Week=w.week.dt.strftime("%b %d"))[
            ["Week", "games", "correct", "week_acc", "week_brier", "run_acc", "run_brier"]]
        tbl.columns = ["Week of", "Games", "Correct", "Accuracy", "Brier",
                       "Running accuracy", "Running Brier"]
        st.dataframe(tbl.iloc[::-1].style.format(
            {"Accuracy": "{:.1%}", "Running accuracy": "{:.1%}", "Brier": "{:.3f}",
             "Running Brier": "{:.3f}", "Correct": "{:.0f}"}), hide_index=True, width="stretch")

        with st.expander("Every game"):
            g = cur.sort_values("start_utc", ascending=False).copy()
            g["Date"] = pd.to_datetime(g.game_date).dt.strftime("%b %d")
            g["Matchup"] = g.away_abbr + " @ " + g.home_abbr
            g["Score"] = (g.away_score.astype(int).astype(str) + "-"
                          + g.home_score.astype(int).astype(str))
            g["Home win prob"] = g.model_prob.map(pct)
            g["Pick"] = np.where(g.model_prob >= .5, g.home_abbr, g.away_abbr)
            g["Winner"] = np.where(g.home_win == 1, g.home_abbr, g.away_abbr)
            g["Hit"] = np.where(g.Pick == g.Winner, "✓", "✗")
            st.dataframe(g[["Date", "Matchup", "Score", "Home win prob", "Pick", "Winner", "Hit"]],
                         hide_index=True, width="stretch")

with tab2:
    st.caption("From Dec 14, 2026 on, every pregame prediction is appended to an append-only "
               "log with the time it was made. A row is never edited after it's written, and "
               "a game that has already started is never logged, so results can't be "
               "back-filled. Each row is graded once the game is final.")
    if not PRED_LOG.exists():
        st.info("No live predictions logged yet.")
    else:
        log = pd.read_csv(PRED_LOG)
        res = feats[["game_id", "completed", "home_score", "away_score", "home_win"]]
        log = log.merge(res, on="game_id", how="left")
        done = log[log.completed == True]  # noqa: E712
        c = st.columns(3)
        c[0].metric("Predictions logged", len(log))
        c[1].metric("Graded", len(done))
        if len(done):
            acc = ((done.home_win_prob >= .5) == (done.home_win == 1)).mean()
            brier = ((done.home_win_prob - done.home_win) ** 2).mean()
            c[2].metric("Live accuracy / Brier", f"{pct(acc)} / {brier:.3f}")
        else:
            c[2].metric("Live accuracy / Brier", "pending")
        log["Logged (ET)"] = pd.to_datetime(log.logged_utc).dt.tz_convert(
            "America/New_York").dt.strftime("%b %d %-I:%M %p")
        log["Tip-off (ET)"] = pd.to_datetime(log.start_utc).dt.tz_convert(
            "America/New_York").dt.strftime("%b %d %-I:%M %p")
        log["Matchup"] = log.away_abbr + " @ " + log.home_abbr
        log["Result"] = np.where(
            log.completed == True,  # noqa: E712
            np.where((log.home_win_prob >= .5) == (log.home_win == 1), "✓ hit", "✗ miss"),
            "pending")
        st.dataframe(log.sort_values("start_utc", ascending=False)[
            ["Logged (ET)", "Tip-off (ET)", "Matchup", "home_win_prob", "pick", "Result"]]
            .rename(columns={"home_win_prob": "Home win prob", "pick": "Pick"}),
            hide_index=True, width="stretch")

footer()
