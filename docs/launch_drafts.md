# Drafts (not posted; for Shivam's review)

## LinkedIn post

I built an NBA forecasting app that grades its own predictions.

Most sports models tell you who will win. I wanted one that says how likely, and then proves
whether those probabilities hold up.

What it does:
- Predicts every game as a win probability (Elo, net rating, rest) and backtests it season by
  season: 68% accuracy and a 0.206 Brier score on 2025-26, beating Elo alone
- Checks calibration, so a 70% call should win about 70% of the time
- Simulates the rest of the season 10,000 times for playoff, play-in and seed odds
- Projects player points, rebounds and assists with 80% ranges that cover about 80% of outcomes
- Logs a daily forward test before tip-off, so results can't be back-filled

The most useful finding: the model's single most confident pick each day comes in a few points
below its stated probability. Picking the top call out of many inflates confidence, so I
measured that gap and corrected for it.

Built with Python, SQL (DuckDB), scikit-learn, Plotly and Streamlit on free public data, with a
GitHub Actions job that refreshes it every morning.

Live app: [link]
Code: [link]

#DataScience #MachineLearning #Forecasting #Analytics #Python

## Portfolio card

**NBA Probabilistic Forecasting.** Game win probabilities, season simulations and player
projections, backtested by season with Brier score, log loss and calibration, plus a timestamped
daily forward test. Python, DuckDB, scikit-learn, Plotly, Streamlit, GitHub Actions.
