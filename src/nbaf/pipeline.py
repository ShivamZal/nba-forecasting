"""End-to-end refresh: download -> warehouse -> features -> backtest -> live log.

Run `python scripts/refresh.py`. Outputs go to data/processed/ (rebuilt each
run) and data/logs/ (append-only, never rewritten).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import data, features, model, simulate
from .config import CURRENT_SEASON, LOG_DIR, PROC_DIR

PRED_LOG = LOG_DIR / "predictions_log.csv"
LOOKAHEAD_DAYS = 2


def now_utc() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc))


def upcoming_predictions(feats: pd.DataFrame, m) -> pd.DataFrame:
    now = now_utc()
    up = feats[(~feats.completed) & (feats.start_utc > now) &
               (feats.start_utc <= now + pd.Timedelta(days=LOOKAHEAD_DAYS))].copy()
    if up.empty:
        return up
    up["model_prob"] = m.predict_proba(up[features.FEATURES])[:, 1]
    return up


def log_predictions(up: pd.DataFrame) -> int:
    """Append pregame predictions for games not yet logged. Never edits old rows."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(PRED_LOG) if PRED_LOG.exists() else pd.DataFrame(columns=["game_id"])
    new = up[~up.game_id.isin(old.game_id)]
    if new.empty:
        return 0
    stamp = now_utc()
    rows = pd.DataFrame({
        "logged_utc": stamp.isoformat(),
        "game_id": new.game_id, "season": new.season,
        "start_utc": new.start_utc.map(lambda t: t.isoformat()),
        "home_abbr": new.home_abbr, "away_abbr": new.away_abbr,
        "home_win_prob": new.model_prob.round(4),
        "pick": new.apply(lambda r: r.home_abbr if r.model_prob >= .5 else r.away_abbr, axis=1),
    })
    assert (pd.to_datetime(rows.start_utc) > stamp).all(), "refusing to log a started game"
    rows.to_csv(PRED_LOG, mode="a", header=not PRED_LOG.exists(), index=False)
    return len(rows)


def run(download: bool = True, force: bool = False) -> dict:
    out = {}
    if download:
        # past seasons rarely change; always re-pull the current season
        data.download(force=force)
        data.download(seasons=[CURRENT_SEASON], force=True)
    data.build_warehouse()
    feats = features.build_features()
    preds, summary = model.backtest(feats)
    m = model.current_model(feats)
    up = upcoming_predictions(feats, m)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(PROC_DIR / "features.parquet", index=False)
    preds.to_parquet(PROC_DIR / "backtest_preds.parquet", index=False)
    summary.to_parquet(PROC_DIR / "backtest_summary.parquet", index=False)
    model.coefficients(m).to_parquet(PROC_DIR / "coefficients.parquet", index=False)
    up.to_parquet(PROC_DIR / "upcoming.parquet", index=False)
    rem = feats[(feats.season == CURRENT_SEASON) & (~feats.completed)
                & (feats.start_utc > now_utc())].copy()
    rem["model_prob"] = m.predict_proba(rem[features.FEATURES])[:, 1]
    rem.to_parquet(PROC_DIR / "remaining.parquet", index=False)
    summ, seeds = simulate.simulate(feats, rem, CURRENT_SEASON, n_sims=10_000)
    summ.to_parquet(PROC_DIR / "sim_summary.parquet", index=False)
    seeds.to_parquet(PROC_DIR / "sim_seeds.parquet", index=False)
    simulate.standings(feats, CURRENT_SEASON).to_parquet(PROC_DIR / "standings.parquet", index=False)
    out["logged"] = log_predictions(up) if not up.empty else 0
    out["upcoming"] = len(up)
    out["last_game"] = str(feats[feats.completed].game_date.max())
    return out
