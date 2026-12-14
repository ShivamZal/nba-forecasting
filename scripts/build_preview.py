"""Build a static, read-only HTML preview of the Streamlit app from the processed data.

The preview uses the same parquet outputs and log files the app reads. It exists so the
app can be reviewed without running Streamlit. Run: python scripts/build_preview.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from nbaf.brief import game_brief  # noqa: E402
from nbaf.config import CURRENT_SEASON, LOG_DIR, PROC_DIR, SOURCE_LABEL  # noqa: E402
from nbaf.model import calibration_table  # noqa: E402

OUT = ROOT / "preview" / "index.html"
ET = "America/New_York"
COLORS = ["#1240e0", "#e0661f", "#8a8f9c"]


def load(name):
    p = PROC_DIR / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def pct(x):
    return f"{100 * x:.1f}%"


def sl(s):
    return f"{s - 1}-{str(s)[-2:]}"


def esc(s):
    return html.escape(str(s))


def table(df, cls=""):
    return df.to_html(index=False, border=0, classes=f"tbl {cls}", escape=True, na_rep="")


def chart(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=48, r=16, t=28, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, system-ui, sans-serif", size=12, color="#7d8496"),
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(gridcolor="rgba(125,132,150,.18)", zerolinecolor="rgba(125,132,150,.3)")
    fig.update_yaxes(gridcolor="rgba(125,132,150,.18)", zerolinecolor="rgba(125,132,150,.3)")
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def metrics(items):
    cells = "".join(f'<div class="metric"><div class="m-label">{esc(a)}</div>'
                    f'<div class="m-value">{esc(b)}</div>'
                    + (f'<div class="m-sub">{esc(c)}</div>' if c else "") + "</div>"
                    for a, b, c in items)
    return f'<div class="metrics">{cells}</div>'


def md(text):
    """Tiny markdown: **bold**, paragraphs and '- ' bullets (brief template output)."""
    import re
    out, items = [], []
    for line in text.splitlines():
        line = esc(line.strip())
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        if line.startswith("- "):
            items.append(f"<li>{line[2:]}</li>")
            continue
        if items:
            out.append("<ul>" + "".join(items) + "</ul>")
            items = []
        if line:
            out.append(f"<p>{line}</p>")
    if items:
        out.append("<ul>" + "".join(items) + "</ul>")
    return "".join(out)


# ---------------------------------------------------------------- sections
def home(summary, upcoming):
    m = summary[summary.model == "Model (logistic)"].sort_values("season")
    mets = metrics([(f"{sl(r.season)} accuracy", pct(r.accuracy),
                     f"Brier {r.brier:.3f} · log loss {r.log_loss:.3f} · {r.games} games")
                    for r in m.itertuples()])
    u = upcoming.sort_values("start_utc").copy()
    t = pd.DataFrame({
        "Tip-off (ET)": pd.to_datetime(u.start_utc).dt.tz_convert(ET).dt.strftime("%a %b %d, %-I:%M %p"),
        "Matchup": u.away_abbr + " @ " + u.home_abbr,
        "Home win prob": u.model_prob.map(pct),
        "Model pick": np.where(u.model_prob >= .5, u.home_abbr, u.away_abbr),
        "Pick prob": u.model_prob.map(lambda p: pct(max(p, 1 - p))),
    })
    return f"""
<p>This app forecasts NBA games as <b>probabilities</b>, then grades itself with proper scoring
rules (Brier score, log loss) and calibration. Every input is pregame information: ratings and
rest come only from games that were final before tip-off.</p>
{mets}
<h3>Upcoming games</h3>{table(t)}"""


def model_page(summary, preds, coefs):
    s = summary.copy()
    s["Season"] = s.season.map(sl)
    show = pd.DataFrame({"Season": s.Season, "Model": s.model, "Games": s.games,
                         "Accuracy": s.accuracy.map(pct),
                         "Brier (lower is better)": s.brier.map("{:.4f}".format),
                         "Log loss (lower is better)": s.log_loss.map("{:.4f}".format)})
    fig = go.Figure()
    for i, (name, d) in enumerate(s.groupby("model", sort=False)):
        fig.add_bar(name=name, x=d.Season, y=d.brier, marker_color=COLORS[i % 3],
                    text=d.brier.map("{:.3f}".format), textposition="outside")
    fig.update_layout(barmode="group", yaxis_title="Brier score (lower is better)", yaxis_range=[0.18, 0.26])
    brier = chart(fig, 320)

    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                    line=dict(dash="dash", color="#8a8f9c"))
    for col, name, c in [("model_prob", "Model", COLORS[0]), ("elo_prob", "Elo only", COLORS[1])]:
        if col in preds:
            t = calibration_table(preds, col)
            fig.add_scatter(x=t.pred, y=t.actual, mode="lines+markers", name=name,
                            line=dict(color=c), marker=dict(size=np.clip(t.games / t.games.max() * 18, 6, 18)),
                            hovertemplate="predicted %{x:.1%}<br>actual %{y:.1%}<extra></extra>")
    fig.update_layout(xaxis_title="Predicted home win probability", yaxis_title="Actual home win rate",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    calib = chart(fig, 400)
    ct = calibration_table(preds)
    ct_show = pd.DataFrame({"Bin": ct.iloc[:, 0].astype(str), "Games": ct.games,
                            "Predicted": ct.pred.map(pct), "Actual": ct.actual.map(pct)})

    c = coefs.sort_values("coef_std")
    fig = go.Figure(go.Bar(x=c.coef_std, y=c.feature, orientation="h", marker_color=COLORS[0]))
    fig.update_layout(xaxis_title="Standardized coefficient (toward home win)")
    coef = chart(fig, 300)
    return f"""
<p class="cap">Walk-forward: each season is predicted by a model trained only on earlier seasons.
The 2026-27 row covers games through the latest result in the data.</p>
{table(show)}
<h3>Brier score by season</h3>{brier}
<h3>Calibration</h3>
<p class="cap">When the model says 70%, does the home team win about 70% of the time? Points near
the dashed line mean well calibrated. Marker size shows how many games fall in the bin.</p>
{calib}
<details><summary>Calibration table (all backtest seasons)</summary>{table(ct_show)}</details>
<h3>What drives the current model</h3>
<p class="cap">Standardized logistic-regression coefficients, trained on all completed games.</p>
{coef}"""


def tracker_page(preds, log, feats):
    d = preds[preds.season == CURRENT_SEASON].copy()
    d["date"] = pd.to_datetime(d.game_date)
    d["correct"] = ((d.model_prob >= .5) == (d.home_win == 1)).astype(int)
    d["sq"] = (d.model_prob - d.home_win) ** 2
    w = d.groupby(pd.Grouper(key="date", freq="W-SUN")).agg(games=("correct", "size"),
                                                         correct=("correct", "sum"), sq=("sq", "sum"))
    w = w[w.games > 0]
    w["run_acc"] = w.correct.cumsum() / w.games.cumsum()
    w["week_acc"] = w.correct / w.games
    w["run_brier"] = w.sq.cumsum() / w.games.cumsum()
    mets = metrics([("Games graded", f"{int(w.games.sum())}", ""),
                    ("Picks correct", f"{int(w.correct.sum())} ({pct(w.run_acc.iloc[-1])})", ""),
                    ("Brier score", f"{w.run_brier.iloc[-1]:.3f}", "season to date"),
                    ("Last week", pct(w.week_acc.iloc[-1]), f"{int(w.games.iloc[-1])} games")])
    fig = go.Figure()
    fig.add_bar(x=w.index, y=w.week_acc, name="Weekly accuracy", marker_color="rgba(18,64,224,.35)")
    fig.add_scatter(x=w.index, y=w.run_acc, name="Season to date", mode="lines+markers",
                    line=dict(color=COLORS[0], width=3))
    fig.add_hline(y=.5, line_dash="dot", line_color="#8a8f9c")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0.3, 0.9])
    trend = chart(fig, 320)

    last = d.sort_values("start_utc", ascending=False).head(12)
    recent = pd.DataFrame({
        "Date": last.date.dt.strftime("%b %d"),
        "Matchup": last.away_abbr + " @ " + last.home_abbr,
        "Score": last.away_score.astype(int).astype(str) + "-" + last.home_score.astype(int).astype(str),
        "Home win prob": last.model_prob.map(pct),
        "Pick": np.where(last.model_prob >= .5, last.home_abbr, last.away_abbr),
        "Winner": np.where(last.home_win == 1, last.home_abbr, last.away_abbr),
        "Hit": np.where(last.correct == 1, "Yes", "No")})

    lg = log.copy()
    lg["Tip-off (ET)"] = pd.to_datetime(lg.start_utc).dt.tz_convert(ET).dt.strftime("%a %b %d, %-I:%M %p")
    lg["Logged (ET)"] = pd.to_datetime(lg.logged_utc).dt.tz_convert(ET).dt.strftime("%b %d, %-I:%M %p")
    lg["Matchup"] = lg.away_abbr + " @ " + lg.home_abbr
    lg["Home win prob"] = lg.home_win_prob.map(pct)
    live = table(lg.sort_values("start_utc")[["Tip-off (ET)", "Matchup", "Home win prob", "pick", "Logged (ET)"]]
                 .rename(columns={"pick": "Pick"}))
    return f"""
<div class="tabs"><span class="tab on">Season so far (walk-forward)</span><span class="tab">Live log</span></div>
<p class="cap">Each {sl(CURRENT_SEASON)} game predicted with only the pregame information the model
would have had. The live log below is the stricter test.</p>
{mets}{trend}
<h3>Most recent graded games</h3>{table(recent)}
<h3>Live log (timestamped before tip-off)</h3>
<p class="cap">From Dec 14, 2026 on, every pregame prediction is appended to an append-only file
before tip-off and graded once the game is final. {len(lg)} logged, none graded yet.</p>
{live}"""


def playoff_page(stand, sim, seeds):
    parts = []
    for conf in ("East", "West"):
        s = stand[stand.conf == conf].sort_values("rank")
        parts.append(f"<h4>{conf}</h4>" + table(pd.DataFrame({
            "#": s["rank"], "Team": s.name, "W": s.w, "L": s.l, "Pct": s.pct.map("{:.3f}".format),
            "GB": s.gb.map("{:.1f}".format), "Point diff / game": s.diff_pg.map("{:+.1f}".format)})))
    odds = []
    for conf in ("East", "West"):
        s = sim[sim.conf == conf].sort_values("make_playoffs", ascending=False)

        def bar(p):
            return f'<div class="pbar"><span style="width:{100 * p:.1f}%"></span><em>{pct(p)}</em></div>'
        rows = "".join(
            f"<tr><td>{esc(r.name)}</td><td>{r.w}-{r.l}</td>"
            f"<td>{r.proj_w:.1f} <span class='muted'>({r.proj_w_p10:.0f}-{r.proj_w_p90:.0f})</span></td>"
            f"<td>{bar(r.top_seed)}</td><td>{bar(r.top6)}</td><td>{bar(r.playin)}</td>"
            f"<td>{bar(r.make_playoffs)}</td><td>{bar(r.lottery)}</td></tr>" for r in s.itertuples())
        odds.append(f"<h4>{conf}</h4><table class='tbl odds'><thead><tr><th>Team</th><th>Record</th>"
                    "<th>Projected wins (80%)</th><th>#1 seed</th><th>Top 6</th><th>Play-in</th>"
                    f"<th>Make playoffs</th><th>Lottery</th></tr></thead><tbody>{rows}</tbody></table>")
    sd = seeds.merge(sim[["team", "conf", "make_playoffs"]], on="team")
    figs = []
    for conf in ("East", "West"):
        x = sd[sd.conf == conf]
        order = sim[sim.conf == conf].sort_values("proj_w").team.tolist()
        pv = x.pivot(index="team", columns="seed", values="prob").reindex(order).fillna(0)
        fig = go.Figure(go.Heatmap(z=pv.values, x=[str(c) for c in pv.columns], y=pv.index,
                                   colorscale=[[0, "rgba(18,64,224,0.02)"], [1, "#1240e0"]],
                                   text=np.where(pv.values >= .005, (pv.values * 100).round(0).astype(int).astype(str) + "%", ""),
                                   texttemplate="%{text}", showscale=False,
                                   hovertemplate="%{y} seed %{x}: %{z:.1%}<extra></extra>"))
        fig.update_layout(title=dict(text=conf, x=0), xaxis_title="Seed")
        figs.append(chart(fig, 440))
    return f"""
<p class="cap">Standings exclude the NBA Cup final, which doesn't count. Odds come from 10,000
simulated rest-of-seasons using the win-probability model, with team-strength uncertainty in each
run and a simulated play-in (seeds 7-10). Tiebreaks are random, a stated simplification.</p>
<h3>Standings</h3><div class="two">{''.join(parts)}</div>
<h3>Simulated odds</h3>{''.join(odds)}
<h3>Seed distribution</h3><div class="two">{''.join(figs)}</div>
<p class="cap">Cells under 0.5% are left blank.</p>"""


def paper_page(settled, retro):
    def summ(s):
        g = s[s.status.isin(["win", "loss"])]
        rows = []
        for k, d in g.groupby("kind"):
            rows.append({"Pick type": k, "Picks": len(d), "Hits": int((d.status == "win").sum()),
                         "Hit rate": pct((d.status == "win").mean()), "Avg model prob": pct(d.prob.mean()),
                         "Staked": f"${d.stake.sum():,.0f}", "P&L": f"${d.pnl.sum():+,.2f}",
                         "ROI": f"{d.pnl.sum() / d.stake.sum():+.1%}"})
        rows.append({"Pick type": "All", "Picks": len(g), "Hits": int((g.status == "win").sum()),
                     "Hit rate": pct((g.status == "win").mean()), "Avg model prob": pct(g.prob.mean()),
                     "Staked": f"${g.stake.sum():,.0f}", "P&L": f"${g.pnl.sum():+,.2f}",
                     "ROI": f"{g.pnl.sum() / g.stake.sum():+.1%}"})
        return pd.DataFrame(rows)

    s = settled.copy()
    s["Fair odds"] = s.fair_decimal.map(lambda x: f"{x:.2f}")
    s["Logged (ET)"] = pd.to_datetime(s.logged_utc).dt.tz_convert(ET).dt.strftime("%b %d, %-I:%M %p")
    s["First tip (ET)"] = pd.to_datetime(s.first_tip_utc).dt.tz_convert(ET).dt.strftime("%-I:%M %p")
    fwd = table(pd.DataFrame({"Slate": s.slate_date, "Type": s.kind, "Pick": s.desc,
                              "Model prob": s.prob.map(pct), "Fair odds": s["Fair odds"],
                              "Logged (ET)": s["Logged (ET)"], "First tip (ET)": s["First tip (ET)"],
                              "Stake": "$10", "Status": s.status}))
    r = retro.copy()
    r = r[r.status.isin(["win", "loss"])].sort_values("slate_date")
    fig = go.Figure()
    for i, (k, d) in enumerate(r.groupby("kind")):
        fig.add_scatter(x=pd.to_datetime(d.slate_date), y=d.pnl.cumsum(), mode="lines", name=k,
                        line=dict(color=COLORS[i % 3]))
    fig.add_hline(y=0, line_color="#8a8f9c", line_dash="dot")
    fig.update_layout(yaxis_title="Cumulative P&L ($, $10 per pick)", yaxis_tickprefix="$")
    curve = chart(fig, 340)
    by_season = []
    for sea, d in r.groupby("season"):
        by_season.append(f"<h4>{sl(sea)}</h4>" + table(summ(d)))
    return f"""
<div class="note">Paper trading only: no real money. With no free sportsbook odds feed available,
every pick is priced at the model's own fair odds (no vig), so this measures whether the model's
probabilities hold up, not real betting returns. $10 flat stake per pick.</div>
<p class="cap">Daily rules: the strongest moneyline, the strongest player over/under (points,
rebounds or assists against a reference line of the season average rounded to the half point),
and a two-leg parlay that joins the two from different games. Each day's picks are written to an
append-only log before the first tip and are never edited after.</p>
<div class="tabs"><span class="tab on">Forward log (live from Dec 14, 2026)</span><span class="tab">Retro test</span></div>
{metrics([("Picks logged", str(len(s)), ""), ("Graded", "0", "games tonight"), ("Hit rate", "pending", ""), ("P&L", "pending", "")])}
{fwd}
<h3>Retro test (same rules, past slates)</h3>
<p class="cap">The same rules applied to every past slate with walk-forward predictions. Useful as
a sanity check, but it is not a forward test.</p>
{curve}{''.join(by_season)}"""


def matchup_page(up, pp):
    out = []
    for g in up.sort_values("start_utc").itertuples(index=False):
        g = pd.Series(g._asdict())
        when = pd.Timestamp(g.start_utc).tz_convert(ET).strftime("%a %b %d, %-I:%M %p ET")
        brief = md(game_brief(g, pp[pp.game_id == g.game_id] if not pp.empty else None))
        rows = []
        for side in ("away", "home"):
            rows.append({"Team": g[f"{side}_abbr"], "Off rating": f"{g[f'{side}_ortg']:.1f}",
                         "Def rating": f"{g[f'{side}_drtg']:.1f}",
                         "Net rating": f"{g[f'{side}_ortg'] - g[f'{side}_drtg']:+.1f}",
                         "Net, last 10": f"{g[f'{side}_net_form']:+.1f}", "Pace": f"{g[f'{side}_pace']:.1f}",
                         "Elo": f"{g[f'{side}_elo']:.0f}", "Days rest": int(g[f"{side}_rest"]),
                         "Back-to-back": "Yes" if g[f"{side}_b2b"] else "No"})
        out.append(f"""<details class="game"{' open' if not out else ''}><summary><b>{esc(g.away_abbr)} @ {esc(g.home_abbr)}</b>
<span class="muted">{esc(when)}</span><span class="pill">{esc(g.home_abbr)} {pct(g.model_prob)}</span></summary>
<div class="brief">{brief}</div>{table(pd.DataFrame(rows))}</details>""")
    return f"""
<p class="cap">In the app you pick a game from a dropdown. Here every game for the next 48 hours is
listed; open one to see its brief and team numbers. The brief is written by a fixed template from
the model's numbers only, with no outside facts.</p>
<div class="note">Injuries: not shown. No free, reliable injury feed is reachable from this app's
data source, so player projections assume the player plays.</div>
{''.join(out)}"""


def props_page(pp, bt):
    d = pp[pp.min_season >= 20].sort_values("pts_p50", ascending=False).head(25)
    show = pd.DataFrame({"Player": d.player, "Team": d.team_abbr,
                         "Opp": np.where(d.home_away == "home", "vs ", "@ ") + d.opp_abbr,
                         "Min (season)": d.min_season.round(1)})
    for s, n in [("pts", "Pts"), ("reb", "Reb"), ("ast", "Ast")]:
        show[n] = d[f"{s}_p50"].round(1)
        show[f"{n} 80%"] = (d[f"{s}_p10"].round(0).astype(int).astype(str) + "-"
                            + d[f"{s}_p90"].round(0).astype(int).astype(str))
    b = bt.copy()
    t = pd.DataFrame({"Season": b.season.map(sl), "Stat": b.stat.str.upper(), "Player-games": b.rows,
                      "MAE model": b.mae_model.map("{:.2f}".format),
                      "MAE season avg": b.mae_season_avg.map("{:.2f}".format),
                      "MAE last 5": b.mae_last5.map("{:.2f}".format),
                      "80% range coverage": b.coverage_80.map(pct)})
    fig = go.Figure()
    for i, (sea, x) in enumerate(b.groupby("season")):
        fig.add_bar(name=sl(sea), x=x.stat.str.upper(), y=1 - x.mae_model / x.mae_season_avg,
                    marker_color=COLORS[i % 3])
    fig.update_layout(barmode="group", yaxis_tickformat=".0%",
                      yaxis_title="Error reduction vs season average")
    return f"""
<h3>Upcoming games</h3>
<p class="cap">Median projection with an 80% range for each player's next game. Top 25 by points
among players averaging 20+ minutes are shown here; the app lists every rotation player.</p>
{table(show)}
<h3>Backtest (walk-forward by season)</h3>
{table(t)}
<p class="cap">MAE = mean absolute error, lower is better. The 80% range should contain the actual
result about 80% of the time.</p>
{chart(fig, 300)}"""


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#0a0d18);--fg:light-dark(#0b0f1a,#e8ebf5);
--muted:light-dark(#5a6275,#9aa2b8);--line:light-dark(#dfe3ee,#232a3d);--zone:light-dark(#eef2ff,#121a33);
--accent:#1240e0;--accent2:light-dark(#1240e0,#7d9bff)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 Inter,system-ui,sans-serif}
header.top{background:var(--accent);color:#fff;padding:22px 32px}
header.top h1{margin:0;font:600 26px/1.2 "Space Grotesk",Inter,sans-serif;letter-spacing:-.01em}
header.top p{margin:6px 0 0;opacity:.85;font-size:14px}
.layout{display:grid;grid-template-columns:230px 1fr;min-height:100vh}
nav{border-right:1px solid var(--line);padding:20px 14px;position:sticky;top:0;align-self:start;height:100vh;background:var(--zone)}
nav a{display:block;padding:7px 10px;border-radius:6px;color:var(--fg);text-decoration:none;font-size:14px}
nav a:hover{background:light-dark(#dfe6ff,#1b2546)}nav .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:4px 10px 8px}
main{padding:8px 36px 60px;min-width:0}
section{border-bottom:1px solid var(--line);padding:28px 0}
section>h2{font:600 22px/1.25 "Space Grotesk",Inter,sans-serif;margin:0 0 4px}
section>.sub{color:var(--muted);margin:0 0 16px;font-size:14px}
h3{font:600 16px "Space Grotesk",Inter,sans-serif;margin:26px 0 8px}h4{margin:14px 0 6px;font-size:14px}
.cap,.muted{color:var(--muted);font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}
.metric{border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.m-label{font-size:12px;color:var(--muted)}.m-value{font:600 26px "Space Grotesk",Inter,sans-serif}.m-sub{font-size:12px;color:var(--muted)}
.tbl{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 10px;font-variant-numeric:tabular-nums}
.tbl th{text-align:left;font-weight:600;border-bottom:2px solid var(--line);padding:6px 8px;white-space:nowrap}
.tbl td{border-bottom:1px solid var(--line);padding:5px 8px}
.tbl tbody tr:hover{background:var(--zone)}
.pbar{position:relative;background:var(--zone);border-radius:4px;height:20px;min-width:90px}
.pbar span{position:absolute;inset:0 auto 0 0;background:light-dark(#b9c8ff,#2a46a8);border-radius:4px}
.pbar em{position:relative;font-style:normal;font-size:12px;padding-left:6px;line-height:20px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.note{background:var(--zone);border-left:3px solid var(--accent);padding:10px 14px;border-radius:4px;font-size:14px;margin:12px 0}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin:12px 0}
.tab{padding:6px 12px;font-size:13px;color:var(--muted)}.tab.on{color:var(--accent2);border-bottom:2px solid var(--accent2)}
details{margin:8px 0}summary{cursor:pointer;font-size:14px}
details.game{border:1px solid var(--line);border-radius:8px;padding:10px 14px}
details.game summary{display:flex;gap:12px;align-items:center}
.pill{margin-left:auto;background:var(--zone);border-radius:99px;padding:2px 10px;font-size:12px}
.brief{font-size:14px;margin:8px 0}.brief p{margin:6px 0}
.banner{background:light-dark(#fff7e6,#2a2210);border-bottom:1px solid var(--line);padding:9px 32px;font-size:13px}
footer{color:var(--muted);font-size:12px;padding:20px 0}
@media(max-width:860px){.layout{grid-template-columns:1fr}nav{display:none}.two{grid-template-columns:1fr}main{padding:8px 16px}}
"""


def build():
    summary, preds, coefs = load("backtest_summary"), load("backtest_preds"), load("coefficients")
    up, pp = load("upcoming"), load("props_upcoming")
    stand, sim, seeds = load("standings"), load("sim_summary"), load("sim_seeds")
    settled, retro, pbt = load("paper_settled"), load("paper_retro"), load("props_backtest_summary")
    feats = load("features")
    log = pd.read_csv(LOG_DIR / "predictions_log.csv")
    last = pd.Timestamp(feats.loc[feats.completed, "game_date"].max())

    sections = [
        ("home", "Home", "Pregame win probabilities, backtested by season and tracked forward.", home(summary, up)),
        ("model", "Win-probability model", "Season-by-season walk-forward backtest", model_page(summary, preds, coefs)),
        ("tracker", "Accuracy tracker", f"{sl(CURRENT_SEASON)} picks against actual results", tracker_page(preds, log, feats)),
        ("playoffs", "Playoff picture", f"{sl(CURRENT_SEASON)} standings and 10,000 simulated seasons", playoff_page(stand, sim, seeds)),
        ("paper", "Paper trading", "Three model picks a day, $10 paper stake each", paper_page(settled, retro)),
        ("matchups", "Matchups", "Pregame team efficiency, rest and model brief for upcoming games", matchup_page(up, pp)),
        ("props", "Player projections", "Points, rebounds and assists with 80% ranges", props_page(pp, pbt)),
    ]
    nav = "".join(f'<a href="#{k}">{esc(t)}</a>' for k, t, _, _ in sections)
    body = "".join(f'<section id="{k}"><h2>{esc(t)}</h2><p class="sub">{esc(s)}</p>{c}</section>'
                   for k, t, s, c in sections)
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>NBA forecasting app preview</title>
<meta name="claude:search" content="Static preview of a Streamlit NBA probabilistic forecasting app: win-probability backtest, calibration, accuracy tracker, playoff simulation, paper-trading test, matchups and player projections.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style></head><body>
<header class="top"><h1>NBA Probabilistic Forecasting</h1>
<p>Static preview of the Streamlit app, built from the same data on Dec 14, 2026. Results through {last:%b %d, %Y}.</p></header>
<div class="banner">Read-only preview: the live app has a sidebar of separate pages, a game dropdown and tabs. Here
the seven pages are stacked on one page. Nothing has been published.</div>
<div class="layout"><nav><div class="lbl">Pages</div>{nav}</nav>
<main>{body}<footer>Data: {esc(SOURCE_LABEL)}. Results through {last:%b %d, %Y}.<br>
Probabilistic forecasting project for analysis and education. Not betting advice. No real money is
placed anywhere in this app.</footer></main></div></body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc)
    print(OUT, f"{len(doc) / 1024:.0f} KB")


if __name__ == "__main__":
    build()
