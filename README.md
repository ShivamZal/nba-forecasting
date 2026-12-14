# NBA Probabilistic Forecasting

A Streamlit app that forecasts NBA games and player stat lines as **probabilities**, then
grades itself with proper scoring rules, calibration and a timestamped forward test.

> Built as an analytics portfolio project. It's a forecasting and model-evaluation exercise,
> not betting advice, and no real money is involved anywhere.

## Problem

Point predictions ("Boston wins") hide how sure a model is. A useful forecast says *how
likely*, and should be judged on whether those probabilities hold up: when it says 70%, the
event should happen about 70% of the time. This project builds that end to end on public
data, from a SQL warehouse to a deployed dashboard, with daily refreshes.

## Data

| Source | What | Cost |
|---|---|---|
| [sportsdataverse / hoopR NBA data](https://github.com/sportsdataverse/sportsdataverse-data/releases) (ESPN-sourced, refreshed daily) | Schedules, results, team and player box scores, 2022-23 to today | Free, no key |

- **Scope:** 2024-25 and 2025-26 (complete) plus 2026-27 to date. 2022-23 and 2023-24 are used
  only to warm up ratings and train.
- **Not available for free here:** sportsbook odds and injury reports. The app says so on
  every page that would use them. No lines or injuries are invented.
- **Pregame vs postgame:** raw files are postgame data. Every model input is rebuilt from games
  that were final *before* the game being predicted; schedule-known facts (date, venue, rest
  days) are the only forward-looking inputs.

## Models

**Game win probability.** Logistic regression on pregame features:
- Elo rating with margin-of-victory updates and 75% season carry-over
- Season-to-date and last-10 net rating (points per 100 possessions), shrunk early in the season
- Rest days and back-to-back flags; neutral-site handling (Paris, Mexico City, NBA Cup)

**Season simulation.** 10,000 Monte Carlo runs of the remaining regular season using model
probabilities plus per-run team-strength uncertainty, a simulated play-in, and playoff /
play-in / seed odds. Ties are broken at random (a stated simplification).

**Player projections.** Gradient boosting (median loss) for points, rebounds and assists from
recent and season minutes, per-36 rates, last season, rest, home/away and opponent stats
allowed. 80% ranges come from out-of-fold error quantiles, binned by projection size.

**Matchup brief.** A fixed template filled only from the model's numbers, so it can't state
anything the model didn't produce.

## Evaluation

Walk-forward by season: each season is predicted by a model trained only on earlier seasons.

| Season | Games | Accuracy | Brier | Log loss | Elo-only Brier | Home-rate baseline Brier |
|---|---|---|---|---|---|---|
| 2024-25 | 1,321 | 66.5% | 0.2105 | 0.607 | 0.2141 | 0.2480 |
| 2025-26 | 1,322 | 68.2% | 0.2058 | 0.598 | 0.2077 | 0.2470 |
| 2026-27 (through Dec 13) | 370 | 63.5% | 0.2223 | 0.636 | 0.2297 | 0.2516 |

The calibration curve tracks the diagonal: games predicted at 60-70% were won 64% of the time,
80-90% were won 84%.

Player projections, mean absolute error vs. simple baselines (2025-26):

| Stat | Model | Season average | Last 5 games | Share inside 80% range |
|---|---|---|---|---|
| Points | 4.53 | 4.69 | 4.78 | 79.8% |
| Rebounds | 1.87 | 1.92 | 1.99 | 80.0% |
| Assists | 1.31 | 1.37 | 1.40 | 80.2% |

## Forward test (paper trading)

Each day the app logs three simulated $10 picks to an append-only CSV **before the first
involved game tips off**: the most confident moneyline, the most confident player over/under,
and a two-leg mixed parlay. With no free odds feed, payouts use the model's own fair odds and
the prop line is a reference line (season average rounded to .5), both labeled in the app. At
fair odds a calibrated model breaks even, so P&L here measures calibration on the model's most
confident calls.

A retro run of the same rules (2025-26 and 2026-27 to date) hit 75.9% of moneylines, 71.1% of
props and 55.2% of parlays. The daily top moneyline averaged a stated 79.7%, so the model's
single most confident call runs a few points hot: the winner's curse from picking the top of
many. Prop probabilities were hotter still (79.8% stated vs 72.8% hit in 2025-26), so they're
now shrunk toward 50% with a factor fit on 2025-26.

## App tabs

1. **Today:** the model's 3 daily paper picks and their record up top, then a card per game
   with a win-chance bar, a one-line brief and a details drawer (ratings, rest, players to watch)
2. **Deep stats:** any player or team over the last 5, 10 or 20 games, with home/away and
   opponent filters, averages against the season, a trend chart and the full game log
3. **Playoff race:** each team's playoff and play-in chance from 10,000 simulated seasons
4. **Picks tracker:** live record and history of the daily picks, plus the retro test
5. **Model performance:** season accuracy, calibration, this season's tracker, the live log,
   player-projection accuracy and how the models work

Screenshots: _to be added after deployment._

## Run it

```bash
pip install -r requirements.txt
python scripts/refresh.py          # download, build warehouse, train, simulate, log
streamlit run app.py
```

`.github/workflows/daily-refresh.yml` reruns the refresh every morning and commits the outputs
and logs.

## Project layout

```
src/nbaf/   config, data (DuckDB warehouse), features, model, simulate, props, paper, brief, logs, pipeline, ui
app.py      entry point with top navigation
views/      the five tabs
scripts/    refresh.py, build_preview.py (static HTML preview)
data/logs/  append-only prediction and paper-pick logs
```

Stack: Python, SQL (DuckDB), pandas, scikit-learn, Plotly, Streamlit, GitHub Actions.
