"""End-to-end refresh: download -> warehouse -> features -> backtest -> live log.

Run `python scripts/refresh.py`. Outputs go to data/processed/ (rebuilt each
run) and data/logs/ (append-only, never rewritten).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import data, features, logs, model, paper, props, simulate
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


def run(download: bool = True, force: bool = False, with_props: bool = True) -> dict:
    out = {}
    if download:
        # past seasons rarely change; always re-pull the current season
        data.download(force=force)
        data.download(seasons=[CURRENT_SEASON], force=True)
    data.build_warehouse()
    logs.write()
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
    if with_props:
        out.update(run_props(feats, preds, up))
    out["upcoming"] = len(up)
    out["last_game"] = str(feats[feats.completed].game_date.max())
    return out


PROP_KEEP = ["game_id", "season", "test_season", "game_date", "start_utc", "athlete_id", "player",
             "team_abbr", "opp_abbr", "home_away", "minutes", "min_season"] + [
    f"{s}{suf}" for s in props.STATS for suf in ["", "_season", "_l5", "_p10", "_p50", "_p90"]]


def run_props(feats: pd.DataFrame, game_preds: pd.DataFrame, up: pd.DataFrame) -> dict:
    out = {}
    pf = props.build_player_features()
    bt_preds, bt_sum = props.backtest(pf)
    bt_sum.to_parquet(PROC_DIR / "props_backtest_summary.parquet", index=False)
    bt_preds[[c for c in PROP_KEEP if c in bt_preds.columns]].to_parquet(
        PROC_DIR / "props_backtest_preds.parquet", index=False)

    # retro paper test (walk-forward, clearly labeled as retroactive)
    paper.retro(game_preds, bt_preds, [2026, CURRENT_SEASON]).to_parquet(
        PROC_DIR / "paper_retro.parquet", index=False)

    models = props.fit_models(pf[pf.season >= props.FIRST_TRAIN_SEASON])
    if up.empty:
        pd.DataFrame().to_parquet(PROC_DIR / "props_upcoming.parquet")
        return out
    fut = props.upcoming_frame(up)
    pp = props.predict(models, fut) if not fut.empty else fut
    keep = [c for c in PROP_KEEP if c in pp.columns and c not in props.STATS]
    pp[keep].to_parquet(PROC_DIR / "props_upcoming.parquet", index=False)
    out["props_upcoming"] = len(pp)

    _save_paper_settled()

    # today's paper picks (ET slate), logged only before the first involved tip-off
    now = now_utc()
    et = up.assign(slate=pd.to_datetime(up.start_utc).dt.tz_convert("America/New_York").dt.date)
    today = now.tz_convert("America/New_York").date()
    slate = et[et.slate == today]
    if not slate.empty and not pp.empty:
        picks = paper.make_picks(slate, pp[pp.game_id.isin(slate.game_id)])
        out["paper_logged"] = paper.log_picks(picks, str(today), slate, now)
    _save_paper_settled()
    return out


def _save_paper_settled() -> None:
    """Grade the append-only pick log into a separate file the app reads."""
    if not paper.PAPER_LOG.exists():
        return
    log = pd.read_csv(paper.PAPER_LOG)
    games = data.query("SELECT game_id, completed, home_abbr, away_abbr, home_score, "
                       "away_score FROM games")
    box = data.query("SELECT game_id, athlete_id, did_not_play, minutes, pts, reb, ast "
                     "FROM player_games")
    s = paper.settle(log, games, box)
    s["leg_results"] = s.leg_results.map(lambda x: ",".join(x))
    s.to_parquet(PROC_DIR / "paper_settled.parquet", index=False)
