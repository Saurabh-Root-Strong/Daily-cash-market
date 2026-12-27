"""
What a player actually did: the parts behind a BUYING / SELLING or BULLISH / BEARISH label.

A net position moves for different reasons. Futures: longs added or closed, shorts added or closed.
Options: calls bought, puts sold (bullish side), calls sold, puts bought (bearish side). This splits the
same levels player_weekly.py reads, so the parts always add up to the change it shows:

    futures  contracts, in the lot size of the last day
    options  % of all open index-option contracts, 5-session sums (raw counts are weekly settlement)

"closed" includes contracts that simply expired: the file cannot tell the two apart.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from src.analytics.big_players import PLAYER_ORDER, _load, _lot_adjust
from src.analytics.player_stance import OPT_SMOOTH, _shares

# leg: (sign in the net position, words when it grows, words when it shrinks)
LEGS = {
    "fut": {"fut_idx_long": (1, "longs added", "longs closed"),
            "fut_idx_short": (-1, "shorts added", "shorts closed")},
    "opt": {"opt_idx_call_long": (1, "more calls bought", "fewer calls bought"),
            "opt_idx_put_short": (1, "more puts sold", "fewer puts sold"),
            "opt_idx_call_short": (-1, "more calls sold", "fewer calls sold"),
            "opt_idx_put_long": (-1, "more puts bought", "fewer puts bought")}}


def leg_levels(wide: dict, smooth: int = OPT_SMOOTH) -> dict:
    """{(player, book): frame of leg levels}; NaN where that book's file is incomplete. smooth=1: each day as it is."""
    least = min(3, smooth)
    _, _, ok = _shares(wide)
    need = ["opt_idx_call_long", "opt_idx_put_long"]
    o_all = sum(wide[p][need].fillna(0.0) for p in PLAYER_ORDER).sum(axis=1).where(ok["opt"])
    o_all = o_all.rolling(smooth, min_periods=least).sum()
    out = {}
    for p in PLAYER_ORDER:
        w = wide[p]
        out[p, "fut"] = pd.DataFrame({c: _lot_adjust(w[c]).where(ok["fut"]) for c in LEGS["fut"]})
        out[p, "opt"] = pd.DataFrame({
            c: (100 * w[c].where(ok["opt"]).rolling(smooth, min_periods=least).sum() / o_all).where(ok["opt"])
            for c in LEGS["opt"]})
    return out


def moved(levels: pd.DataFrame, book: str, a, b) -> list[dict]:
    """Each leg's change from session a to session b, the biggest first. "push" = its effect on the net position."""
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    if a not in levels.index or b not in levels.index:
        return []
    d = levels.loc[b] - levels.loc[a]
    if d.isna().any():
        return []
    out = [{"what": up if d[c] > 0 else down, "size": float(abs(d[c])), "push": float(sign * d[c])}
           for c, (sign, up, down) in LEGS[book].items()]
    return sorted(out, key=lambda x: -x["size"])


def main_reason(parts: list[dict], side: str) -> str | None:
    """The biggest part that pushed the way the label says."""
    s = {"up": 1, "down": -1}.get(side, 0)
    return next((x["what"] for x in parts if x["push"] * s > 0), None)


def get_player_legs(as_of: date) -> dict:
    """{(player, book): leg levels, all history (the weekly table can start in 2018)} on data <= as_of; {} when it cannot be read."""
    try:
        got = _load(as_of)
    except Exception:                                       # noqa: BLE001
        return {}
    return {} if got is None else leg_levels(got[0])
