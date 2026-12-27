"""
Back date on Big Players (F&O): the page as it read after a past close, and what happened next.
Numbers: src/analytics/player_replay.py. This file only draws.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.analytics.player_replay import FIRST, LINEUP, PRESS_H, SHORT_H, session_on_or_before
from src.dashboard.views.player_stance_table import FUT, NAMES, OPT, _chips

_KEY = "bp_back_date"
_GREEN, _RED, _AMBER = "rgba(38,166,91,0.30)", "rgba(229,57,53,0.30)", "rgba(255,193,7,0.25)"
FLAT_MOVE = 0.1            # % either side of zero: Nifty went nowhere
_SIDE = {"up": 1, "down": -1}
_BOOK = {"fut": "futures", "opt": "options"}
C_BOOK, C_TREND, C_T10, C_N10, C_SHORT, C_T2, C_N2 = (
    "Player", "Normal view then", f"Same {PRESS_H} sessions later?", f"Nifty next {PRESS_H} sessions",
    "Next 1–2 days read then", f"Same {SHORT_H} sessions later?", f"Nifty next {SHORT_H} sessions")
_NIFTY_HELP = ("Nifty from the NEXT session's open (NSE publishes the file in the evening, so that is the first price "
               "you could deal at). Green = it went this player's way, red = against them. The four players always add to zero, so "
               "someone is on the right side every time: one date proves nothing.")
HELP = {
    C_BOOK: "Player and which book. DII options are left out when they are too small to read.",
    C_TREND: "The normal-view stance (about 21 sessions) and its pressure, exactly as the table above showed it that evening.",
    C_T10: f"What the pressure % was forecasting: does the same label show {PRESS_H} sessions on? ✅ yes · ❌ no · "
           "🟡 yes, but it changed and came back in between. Then the day it really ended.",
    C_N10: _NIFTY_HELP,
    C_SHORT: "The last-5-session read and its pressure that evening.",
    C_T2: f"Does the same 5-session label show {SHORT_H} sessions on? ✅ yes · ❌ no · 🟡 yes, but it changed and came "
          "back in between.",
    C_N2: _NIFTY_HELP,
}
N_HELP = {
    "Nifty after": "Sessions counted from the back date.",
    "Close": "Nifty's close on that session.",
    "From that day's close": "Move since the back date's close: what a chart shows.",
    "From the next open": "Move since the next session's open: the first price anyone who read this page could get.",
    "Usual size": "The middle size of a Nifty move over that many sessions, up or down, in the year before the back "
                  "date. A move smaller than this is ordinary.",
    "Same line-up before": "Earlier sessions when FII, Pro and Client futures all had these same three stances: how "
                           "often Nifty was higher that many sessions later, against any day. Only outcomes already "
                           f"known on the back date. 'times' = cases far enough apart not to overlap; under 20 = no %.",
}


def pick_date(day: date) -> date:
    """The box at the top of the page. Returns the session the whole page should show."""
    hi = day - timedelta(days=1)
    v = st.session_state.get(_KEY)
    if v is not None and not (FIRST <= v <= hi):            # the sidebar date moved back past it
        st.session_state[_KEY] = None
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    pick = c1.date_input("Back date", value=None, min_value=FIRST, max_value=hi, key=_KEY, format="DD/MM/YYYY",
                         help="See this page as it read after that day's close, then what each player and Nifty did "
                              f"next. Goes back to {FIRST:%d %b %Y}. Clear the box to come back.")
    if pick is None:
        c2.caption(f"Pick a past date to see each player's view that day and what Nifty did next (now: {day:%d %b %Y}).")
        return day
    view = session_on_or_before(day, pick)
    if view is None:
        c2.markdown(f":orange[⚠ No participant file on or before {pick:%d %b %Y} — showing {day:%d %b %Y}.]")
        return day
    note = f" No file for {pick:%a %d %b}: the session before it." if view != pick else ""
    c2.markdown(f":blue-background[📅 **As it read after the close of {view:%a %d %b %Y}**]{note} "
                f"Clear the date to return to {day:%d %b %Y}.")
    return view


def _said(book: str, label: str, pressure) -> str:
    chip = (FUT if book == "fut" else OPT).get(label, "—")
    return chip + (f" · {pressure:.0%}" if pressure is not None else "")


def _became(book: str, f: dict, long: bool) -> str:
    """'✅ yes — until FLAT on 12 Dec'. `long` adds when it ended."""
    if f["label"] == "no data":
        return "—"
    word = lambda x: (FUT if book == "fut" else OPT)[x].split(" ", 1)[1]                    # noqa: E731
    day = lambda d: f"{d:%d %b}" if d.year == f["end"].year else f"{d:%d %b %Y}"            # noqa: E731
    turn = f"{word(f['flip_to'])} on {day(f['flip_on'])}" if f["flip_n"] else None
    if f["unread"]:
        return "— (that session's file is unreadable)"
    if f["same"] is None:
        return f"not known yet ({f['after']} of {f['h']} sessions)" + (f" · turned {turn}" if turn else "")
    if not f["same"]:
        return f"❌ no — {turn}"
    if f["flip_n"] and f["flip_n"] <= f["h"]:
        return f"🟡 yes, but {turn} in between"
    if not long:
        return "✅ yes"
    return (f"✅ yes — until {turn}" if turn
            else f"✅ yes — still {word(f['label'])} on {day(f['end'])}")


def _pc(x: float) -> str:
    return "0.0%" if abs(x) < 0.05 else f"{x:+.1f}%"


def _way(label: str, move: float | None) -> str:
    if label == "no data":
        return "—"
    if move is None:
        return "not known yet"
    if label not in _SIDE:
        return f"{_pc(move)} · no side"
    if abs(move) < FLAT_MOVE:
        return f"{_pc(move)} · about flat"
    return f"{_pc(move)} · " + ("their way" if move * _SIDE[label] > 0 else "against them")


def _moves(rep: dict) -> dict:
    return {r["h"]: r["from_open"] for r in rep["nifty"] if r["from_open"] is not None}


def player_rows(said: dict, rep: dict) -> list[dict]:
    mv = _moves(rep)
    out = []
    for r in said["rows"]:
        for b in ("fut", "opt"):
            if r[b]["stance"] == "too small":
                continue
            f = rep["labels"][r["name"], b]
            out.append({
                C_BOOK: f"{NAMES[r['name']].split(' · ')[0]} · {_BOOK[b]}",
                C_TREND: _said(b, r[b]["stance"], r[b]["pressure"]),
                C_T10: _became(b, f["trend"], True), C_N10: _way(r[b]["stance"], mv.get(PRESS_H)),
                C_SHORT: _said(b, r[b]["short"]["stance"], r[b]["short"]["pressure"]),
                C_T2: _became(b, f["short"], False), C_N2: _way(r[b]["short"]["stance"], mv.get(SHORT_H))})
    return out


def _and(xs: list) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def nifty_rows(rep: dict) -> list[dict]:
    out = []
    for r in rep["nifty"]:
        name = "next session" if r["h"] == 1 else f"{r['h']} sessions"
        if r["times"] is None:
            before = "—"
        elif not r["times"]:
            before = "never before"
        elif r["up"] is None:
            before = f"only {r['times']} time{'s' if r['times'] != 1 else ''} before"
        else:
            before = f"rose {r['up']:.0f}% of {r['times']} times · any day {r['base']:.0f}%"
        out.append({"Nifty after": name + (" (latest)" if r["latest"] else ""),
                    "Close": "not yet" if r["date"] is None else f"{r['close']:,.0f} · {r['date']:%d %b %Y}",
                    "From that day's close": "—" if r["date"] is None else f"{_pc(r['from_close'])}",
                    "From the next open": "—" if r["date"] is None else f"{_pc(r['from_open'])}",
                    "Usual size": "—" if r["usual"] is None else f"±{r['usual']:.1f}%", "Same line-up before": before})
    return out


def story(said: dict, rep: dict) -> list[str]:
    """The answer in one line per read, then whether this line-up ever told anything."""
    mv, out = _moves(rep), []
    for h, key, name in ((SHORT_H, "short", "Next 1–2 days"), (PRESS_H, "trend", "Normal view")):
        if h not in mv:
            out.append(f"**{name}:** not known yet, only {rep['after']} of {h} sessions have passed.")
            continue
        side = {r["name"]: r["fut"]["short"]["stance"] if key == "short" else r["fut"]["stance"] for r in said["rows"]}
        m = mv[h]
        how = f"Nifty {'rose' if m > 0 else 'fell'} {abs(m):.1f}% in {h} sessions" if abs(m) >= FLAT_MOVE else \
            f"Nifty was about flat ({_pc(m)}) after {h} sessions"
        if abs(m) < FLAT_MOVE:
            out.append(f"**{name}:** {how}.")
            continue
        with_ = [p for p, s in side.items() if _SIDE.get(s, 0) * m > 0]
        no = [p for p, s in side.items() if _SIDE.get(s, 0) * m < 0]
        bits = ([f"{_and(with_)} futures were on that side"] if with_ else []) + \
            ([f"{_and(no)} on the other"] if no else [])
        out.append(f"**{name}:** {how}" + (f". {', '.join(bits)}." if bits else ". No player had a side in futures."))
    seen = [r for r in rep["nifty"] if r["up"] is not None]
    if seen:
        do = {"up": "buying", "down": "selling", "flat": "flat"}
        who = ", ".join(f"{p} {do[rep['lineup'][p]]}" for p in LINEUP)
        real = [r for r in seen if r["real"]]
        out.append(f"**Same line-up before ({who}):** " + (
            "Nifty was higher " + ", ".join(f"{r['up']:.0f}% of the time after {r['h']} session{'s' if r['h'] > 1 else ''} "
                                            f"(any day {r['base']:.0f}%)" for r in real)
            + f". Bigger than chance usually gives, but {len(seen)} were checked at once, so not proof." if real else
            "Nifty did about what it does on any day. Not a signal."))
    return out


def _tint(v) -> str:
    v = str(v)
    c = (_GREEN if v.startswith("✅") or v.endswith("their way") else
         _RED if v.startswith("❌") or v.endswith("against them") else _AMBER if v.startswith("🟡") else None)
    return f"background-color: {c}" if c else ""


def _fit(col: str, vals) -> int:
    return int(min(320, max(6.0 * len(col) + 28, 6.2 * max((len(str(v)) for v in vals), default=0) + 26)))


def _draw(rows: list[dict], help_: dict, chips: tuple = ()) -> None:
    df = pd.DataFrame(rows)
    width = {c: _fit(c, df[c]) + (14 if c in chips else 0) for c in df}
    cfg = {c: st.column_config.TextColumn(c, help=help_[c], width=width[c]) for c in df}
    _chips(df, cfg, chips, help_, width)
    st.dataframe(df.style.map(_tint, subset=[c for c in df if c not in chips]), hide_index=True, width="stretch",
                 column_config=cfg, height=35 * (len(df) + 1) + 16)


def render_next(d0: date, day: date, said: dict) -> None:
    """Under the table of a back date: what the players and Nifty did afterwards."""
    from src.dashboard.cache.queries import cached_player_replay
    rep = cached_player_replay(d0, day)
    with st.container(border=True):
        st.markdown(f"#### What happened next — after {d0:%a %d %b %Y}")
        if rep.get("error"):
            st.info(rep["error"])
            return
        if not rep["after"]:
            st.caption(f"No session on record after {d0:%d %b %Y} yet.")
            return
        for line in story(said, rep):
            st.markdown(line)
        st.markdown("**Nifty**")
        _draw(nifty_rows(rep), N_HELP)
        st.markdown("**Each player** — what they showed that evening, and what became of it")
        _draw(player_rows(said, rep), HELP, (C_TREND, C_SHORT))
        st.caption("One date is one example, not proof. The four players always add to zero, so whichever way Nifty "
                   "goes, someone was on the right side. The % beside a stance is the chance the LABEL lasts, not that "
                   "Nifty follows it.")
