"""Folded box under Sector Performance's heading: which sectors carry Nifty's big moves, and how much of Nifty's weight
stands on each side today. Past figures: data/big_nifty_moves/summary.json (scripts/study_big_nifty_moves.py)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics.sector_stance import STANCE_CHIP
from src.dashboard.cache.queries import cached_nifty_sector_weights
from src.dashboard.views import index_performance as ip

_FILE = Path(__file__).resolve().parents[3] / "data" / "big_nifty_moves" / "summary.json"

W, ST = "Now: Nifty weight", "Now: Master stance"
UP, DN = "Past: share of Nifty's gain", "Past: share of Nifty's loss"
BEAT, FELL = "Past: rose more than Nifty", "Past: fell more than Nifty"

_HELP = {
    "Sector": "Largest part of Nifty 50 first. '—' = no stock of this sector is in Nifty 50: it can move along with Nifty "
              "but adds no points to it.",
    W: "How much of Nifty 50 this sector is, at the close of the date in the title. From NSE's stock weights.",
    ST: "The same label as in the main table, on the date in the title.",
    UP: "In a usual (median) rally of 4% or more, the part of Nifty's points that came from this sector. Above its weight = "
        "it did more than its size. Uses today's Nifty stocks and weights, moved back by price.",
    DN: "The same for falls of 4% or more.",
    BEAT: "In how many of the big rallies the sector rose more than Nifty. 50 in 100 = no better than a coin.",
    FELL: "In how many of the big falls the sector dropped more than Nifty. Low = it held up better.",
}


def split(weights: dict, stance: dict) -> dict:
    """{'long' / 'short' / 'flat' / 'no data': share of Nifty's weight}."""
    tot = sum(weights.values())
    out: dict = {}
    for s, w in weights.items():
        k = stance.get(s, "no data")
        out[k] = out.get(k, 0.0) + w / tot
    return out


def table(study: dict, weights: dict, stance: dict) -> pd.DataFrame:
    up, dn = study["RALLY"], study["FALL"]
    tot = sum(weights.values())
    rows = []
    for s in sorted(up["sectors"], key=lambda x: (-weights.get(x, 0.0), -up["sectors"][x]["beat"], x)):
        a, b, w = up["sectors"][s], dn["sectors"][s], weights.get(s, 0.0) / tot if tot else 0.0
        rows.append({"Sector": s, W: f"{w:.0%}" if w >= .005 else "under 1%" if w else "—",
                     ST: [f"F{STANCE_CHIP.get(stance.get(s), '—')}"],
                     UP: f"{a['share']:.0%}" if w else "—", DN: f"{b['share']:.0%}" if w else "—",
                     BEAT: f"{a['beat'] * 100:.0f} in 100", FELL: f"{b['beat'] * 100:.0f} in 100"})
    return pd.DataFrame(rows)


def render(day: date, latest: date, stance: dict) -> None:
    """Never breaks the page: what cannot be read is said in one line."""
    try:
        study = json.loads(_FILE.read_text(encoding="utf-8"))
        weights = cached_nifty_sector_weights(day, latest)
    except Exception as e:                                              # noqa: BLE001 - the stance table stands
        st.caption(f":orange[⚠ Big Nifty moves not read ({type(e).__name__})]")
        return
    now = split(weights, stance) if weights else {}
    title = "Big Nifty moves: which sectors carry them"
    tag = {k: f":{c}[**{now.get(k, 0):.0%} {k.upper()}**]" for k, c in (("long", "green"), ("short", "red"), ("flat", "gray"))}
    side = " · ".join(tag.values())
    if now:
        title += f" · Nifty by weight on {day:%d %b %Y}: {side}"
    with st.expander(title, icon=":material/insights:"):
        up, dn = study["RALLY"], study["FALL"]
        years = f"{study['from'][:4]}–{study['to'][:4]}"
        if now:
            st.markdown(f"**Now ({day:%d %b %Y}, after the close).** Nifty's weight by its sectors' trend: {side}. "
                        "This is not the chance of a rise or fall.")
        st.markdown(
            f"**Past ({years}): {up['n']} big rallies and {dn['n']} big falls**, each 4% or more (about 1,000 points today).\n"
            f"- **Banks move Nifty the most:** the biggest part in {up['sectors']['Banking']['top'] * 100:.0f} of 100 big rallies and "
            f"{dn['sectors']['Banking']['top'] * 100:.0f} of 100 big falls, as they are about a third of Nifty.\n"
            "- **Move more than Nifty, up and down:** Financial Services, Realty, Infrastructure, Metals.\n"
            "- **Fall less, but also rise less:** FMCG, Pharma.\n"
            "- **No sector warns before a crash.** IT came closest: when IT was SHORT, a 4% fall followed within 20 sessions 31 "
            "times in 100, otherwise 15. In 2014–17 that did not work, so do not rely on it.")
        rows = table(study, weights, stance)
        st.dataframe(rows, hide_index=True, width="stretch", height=38 + 35 * len(rows),
                     column_config={c: ip._tag_col(c, h, 115) if c == ST else st.column_config.TextColumn(c, help=h, width=205 if c == "Sector" else None)
                                    for c, h in _HELP.items()})
        st.caption(f"**Now** columns = {day:%d %b %Y}. **Past** columns = {years}, the same for every date you pick. Hover a column "
                   "title for its meaning. A record of past moves, not a forecast.")
