"""Win-probability model and season-by-season walk-forward backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SCOPE_SEASONS
from .features import FEATURES

FIRST_TRAIN_SEASON = 2024   # 2023 is used only to warm up Elo/net ratings


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def fit(train: pd.DataFrame):
    m = make_model()
    m.fit(train[FEATURES], train["home_win"].astype(int))
    return m


def metrics(y, p) -> dict:
    y = np.asarray(y, dtype=float); p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return dict(games=len(y), accuracy=float(((p >= .5) == (y == 1)).mean()),
                brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])))


def backtest(feats: pd.DataFrame):
    """Train on all seasons before S, test on S. Returns (per-game preds, summary)."""
    done = feats[feats.completed & feats.home_win.notna()]
    preds, summary = [], []
    for s in SCOPE_SEASONS:
        train = done[(done.season >= FIRST_TRAIN_SEASON) & (done.season < s)]
        test = done[done.season == s].copy()
        if test.empty or train.empty:
            continue
        m = fit(train)
        test["model_prob"] = m.predict_proba(test[FEATURES])[:, 1]
        test["test_season"] = s
        preds.append(test)
        for name, col in [("Model (logistic)", "model_prob"), ("Elo only", "elo_prob")]:
            summary.append(dict(season=s, model=name, **metrics(test.home_win, test[col])))
        base = np.full(len(test), train.home_win.mean())
        summary.append(dict(season=s, model="Baseline (home win rate)",
                            **metrics(test.home_win, base)))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(summary)


def calibration_table(preds: pd.DataFrame, col="model_prob", bins=10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    d = preds.assign(bin=pd.cut(preds[col], edges, include_lowest=True))
    t = d.groupby("bin", observed=True).agg(pred=(col, "mean"), actual=("home_win", "mean"),
                                           games=("home_win", "size")).reset_index()
    t["bin"] = t["bin"].astype(str)
    return t


def current_model(feats: pd.DataFrame):
    """Model for live predictions: trained on every completed game so far."""
    done = feats[feats.completed & feats.home_win.notna() & (feats.season >= FIRST_TRAIN_SEASON)]
    return fit(done)


def coefficients(m) -> pd.DataFrame:
    lr = m.named_steps["logisticregression"]
    return pd.DataFrame({"feature": FEATURES, "coef_std": lr.coef_[0]}).sort_values(
        "coef_std", key=abs, ascending=False)
