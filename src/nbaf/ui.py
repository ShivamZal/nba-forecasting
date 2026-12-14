"""Shared Streamlit helpers."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from .config import PROC_DIR, SOURCE_LABEL

ET = "America/New_York"
DISCLAIMER = ("Probabilistic forecasting project for analysis and education. "
              "Not betting advice. No real money is placed anywhere in this app.")

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1150px;}
.pbar {display:flex; height:30px; border-radius:8px; overflow:hidden; font-size:.85rem;
       font-weight:600; margin:.35rem 0 .4rem;}
.pbar div {display:flex; align-items:center; padding:0 .6rem; white-space:nowrap;}
.pbar .fav {background:#1d428a; color:#fff;}
.pbar .dog {background:rgba(128,128,128,.18);}
.pbar .r {justify-content:flex-end;}
.muted {opacity:.7; font-size:.85rem;}
.pick-kind {font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7;}
.pick-desc {font-size:1.02rem; font-weight:600; margin:.15rem 0 .1rem; line-height:1.3;}
.chip {display:inline-block; padding:.05rem .55rem; border-radius:99px; font-size:.75rem;
       background:rgba(128,128,128,.16); margin-right:.3rem;}
.chip.win {background:rgba(22,163,74,.2);} .chip.loss {background:rgba(220,38,38,.2);}
</style>
"""


def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load(name: str) -> pd.DataFrame:
    path = PROC_DIR / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def season_label(s: int) -> str:
    return f"{s - 1}-{str(s)[-2:]}"


def header(title: str, subtitle: str = "") -> None:
    setup()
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


def pct0(x: float) -> str:
    return f"{100 * x:.0f}%"


def et_time(ts) -> str:
    return pd.Timestamp(ts).tz_convert(ET).strftime("%-I:%M %p")


def prob_bar(away: str, home: str, p_home: float) -> str:
    """Two-sided bar: away on the left, home on the right; the favorite is shaded."""
    a, h = 1 - p_home, p_home
    left = "fav" if a >= h else "dog"
    right = "fav" if h > a else "dog"
    return (f'<div class="pbar"><div class="{left}" style="width:{max(a, .2) * 100:.0f}%">'
            f'{html.escape(away)} {a:.0%}</div><div class="{right} r" '
            f'style="width:{max(h, .2) * 100:.0f}%">{html.escape(home)} {h:.0%}</div></div>')


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{html.escape(text)}</span>'
