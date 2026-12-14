"""Matchup briefs written only from the model's own numbers.

Deterministic templates: every sentence is filled from a computed field, so the
brief can't state anything the model didn't produce. No language-model API is
called (that would need a paid key).
"""
from __future__ import annotations

import pandas as pd

from .props import STAT_NAMES


def _team_line(abbr, ortg, drtg, net_form, rest, b2b):
    rest_txt = "on the second night of a back-to-back" if b2b else f"with {int(rest)} days' rest" \
        if rest < 5 else "well rested"
    return (f"{abbr} scores {ortg:.1f} and allows {drtg:.1f} points per 100 possessions "
            f"(net {ortg - drtg:+.1f}), has a {net_form:+.1f} net rating over its last 10, "
            f"and comes in {rest_txt}.")


def game_brief(g: pd.Series, players: pd.DataFrame | None = None) -> str:
    p = float(g.model_prob)
    fav, dog = (g.home_abbr, g.away_abbr) if p >= .5 else (g.away_abbr, g.home_abbr)
    pf = max(p, 1 - p)
    strength = ("a coin flip" if pf < .55 else "a slight edge" if pf < .62 else
                "a clear edge" if pf < .72 else "a strong edge")
    venue = "at a neutral site" if g.neutral_site else f"in {g.home_abbr}'s building"
    parts = [f"**{g.away_abbr} @ {g.home_abbr}.** The model gives {fav} {strength}: "
             f"{pf:.0%} to win {venue} (fair odds {_american(pf)}).",
             _team_line(g.home_abbr, g.home_ortg, g.home_drtg, g.home_net_form, g.home_rest,
                        g.home_b2b),
             _team_line(g.away_abbr, g.away_ortg, g.away_drtg, g.away_net_form, g.away_rest,
                        g.away_b2b)]
    pace = (g.home_pace + g.away_pace) / 2
    parts.append(f"The two teams' average pace is {pace:.1f} possessions per game, "
                 f"and the Elo gap is {abs(g.elo_diff):.0f} points in "
                 f"{g.home_abbr if g.elo_diff >= 0 else g.away_abbr}'s favor.")
    if players is not None and not players.empty:
        top = players.sort_values("pts_p50", ascending=False).head(2)
        lines = [f"{r.player} ({r.team_abbr}) {r.pts_p50:.1f} pts, 80% range "
                 f"{r.pts_p10:.0f}-{r.pts_p90:.0f}" for r in top.itertuples()]
        parts.append("Top scoring projections, if they play: " + "; ".join(lines) + ".")
    parts.append(f"Upset chance for {dog}: {1 - pf:.0%}.")
    return " ".join(parts)


def _american(p: float) -> str:
    return f"-{round(100 * p / (1 - p))}" if p >= .5 else f"+{round(100 * (1 - p) / p)}"


def stat_label(s: str) -> str:
    return STAT_NAMES.get(s, s)


def short_brief(g: pd.Series) -> str:
    """One plain-English line for a game card, from model numbers only."""
    p = float(g.model_prob)
    fav, dog = (g.home_abbr, g.away_abbr) if p >= .5 else (g.away_abbr, g.home_abbr)
    pf = max(p, 1 - p)
    lead = ("Toss-up" if pf < .55 else f"{fav} slight favorite" if pf < .62 else
            f"{fav} favored" if pf < .72 else f"{fav} big favorite")
    notes = []
    if g.home_b2b != g.away_b2b:
        notes.append(f"{g.home_abbr if g.home_b2b else g.away_abbr} on a back-to-back")
    form_gap = g.home_net_form - g.away_net_form
    if abs(form_gap) >= 6:
        hot = g.home_abbr if form_gap > 0 else g.away_abbr
        notes.append(f"{hot} playing much better over the last 10")
    if not notes:
        if pf >= .62:
            notes.append(f"{dog} upset chance {1 - pf:.0%}")
        else:
            notes.append("ratings are close")
    return f"{lead}: {', '.join(notes)}."
