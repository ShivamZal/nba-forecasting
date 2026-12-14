"""Shared Streamlit helpers."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .config import PROC_DIR, SOURCE_LABEL

DISCLAIMER = ("Probabilistic forecasting project for analysis and education. "
              "Not betting advice. No real money is placed anywhere in this app.")


@st.cache_data(ttl=3600)
def load(name: str) -> pd.DataFrame:
    path = PROC_DIR / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def season_label(s: int) -> str:
    return f"{s - 1}-{str(s)[-2:]}"


def header(title: str, subtitle: str = "") -> None:
    st.set_page_config(page_title=f"NBA Forecasting | {title}", page_icon="🏀", layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def footer() -> None:
    feats = load("features")
    last = feats.loc[feats.completed, "game_date"].max() if not feats.empty else None
    st.divider()
    st.caption(f"Data: {SOURCE_LABEL}. Results through {pd.Timestamp(last):%b %d, %Y}."
               if last is not None else f"Data: {SOURCE_LABEL}.")
    st.caption(DISCLAIMER)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"
