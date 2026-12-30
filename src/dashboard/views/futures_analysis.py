"""
Futures Analysis — who did what in futures, one column per session.

Same layout and words as Options Analysis, from the official end-of-day bhavcopy.

  Index futures  one index: all months together and month by month
  Stock futures  the same page for one F&O stock
  All stocks     every F&O stock on one row, plus sectors; click a stock to open it
  Scores         the older composite stock score, with its measured record

All numbers come from src/analytics/futures_board.py; this file only draws.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import futures_blocks as fx
from src.analytics import futures_board as fb
from src.analytics import options_board as ob
from src.analytics import futures_stance as fs
from src.dashboard.cache.queries import (
    cached_fno_dates_available, cached_fno_latest, cached_futures_board, cached_futures_sessions,
    cached_futures_universe, cached_lean_row, cached_stance_board, cached_stance_panel, cached_stock_futures_scan,
)

_NAMES = {"NIFTY": "Nifty 50", "BANKNIFTY": "Bank Nifty", "FINNIFTY": "Fin Nifty",
          "MIDCPNIFTY": "Midcap Select", "NIFTYNXT50": "Nifty Next 50",
          "NIFTYFPI": "Nifty India FPI 150"}
_VIEWS = ["Index futures", "Stock futures", "All stocks", "Scores"]
_UP, _DN, _FLAT = "#1f9d55", "#d64545", "#3a3f47"
_EFFECT = ["helps it UP", "pushes it DOWN", "no clear effect"]
_WORD = {"Long build-up": "Long build", "Short build-up": "Short build",
         "Short covering": "Covering", "Long unwinding": "Unwinding", "Quiet": "·",
         "Unclear": "?", "Roll": "roll"}
_CODE = {"Long build-up": "LB", "Short build-up": "SB", "Short covering": "SC",
         "Long unwinding": "LU", "Quiet": "·", "Unclear": "?", "Roll": "r"}
_FOUR = ["Long build-up", "Short covering", "Short build-up", "Long unwinding"]
_FOUR_COL = ["#22b864", "#8fdcae", "#e04848", "#f2a7a7"]
_Y_W = 92


def _n(v, fmt: str = ",.0f", dash: str = "—") -> str:
    return dash if v is None or not np.isfinite(v) else format(v, fmt)


def _name(s: str) -> str:
    return _NAMES.get(s, s)


def _left(n: int, known: bool = True) -> str:
    if n == 0:
        return "expires today"
    return f"{'' if known else '~'}{n} session{'' if n == 1 else 's'} left"


def _dot(lean: int) -> str:
    return "🟢" if lean > 0 else "🔴" if lean < 0 else "⚪"


def _colour():
    return alt.Color("effect:N", legend=None, scale=alt.Scale(domain=_EFFECT, range=[_UP, _DN, _FLAT]))


def _eff(lean) -> np.ndarray:
    lean = pd.Series(lean)
    return np.select([lean > 0, lean < 0], _EFFECT[:2], _EFFECT[2])


# ── entry ───────────────────────────────────────────────────────────────────────────────
def render(selected_date: date) -> None:
    from src.data.connection import is_lock_error
    try:
        _page(selected_date)
    except Exception as exc:                                           # noqa: BLE001
        if not is_lock_error(exc):
            raise
        st.warning("The nightly update is writing to the database. This page works again when "
                   "it finishes, usually within a few minutes.")
        if st.button("Try again", key="fa_retry"):
            st.rerun()


def _page(selected_date: date) -> None:
    st.subheader("📈 Futures Analysis")
    dates = cached_fno_dates_available()
    if not dates:
        st.warning("No F&O bhavcopy loaded yet. Run `python -m src.cli backfill-fno`.")
        return
    start = next((i for i, d in enumerate(dates) if d <= selected_date), 0)
    c1, c2 = st.columns([1, 2.4], vertical_alignment="bottom")
    day = c1.selectbox("Session", dates, index=start, key=f"fa_date_{selected_date}",
                       format_func=lambda d: d.strftime("%d %b %Y (%a)"),
                       help="Follows the sidebar's date; change it here to look further back.")
    view = c2.segmented_control("View", _VIEWS, default=_VIEWS[0], key="fa_view",
                                label_visibility="collapsed") or _VIEWS[0]
    if dates[start] != selected_date:
        st.caption(f"⚠️ No F&O file for {selected_date:%d %b %Y} — showing {dates[start]:%d %b %Y}.")
    # Streamlit forgets a widget the moment a view does not draw it: coming back from All stocks
    # would reset the symbol, expiry and gap. Re-assigning keeps them for the session.
    for k in list(st.session_state):
        if str(k).startswith(('fa_index', 'fa_stock',)) \
                and k != "oa_exp_idx":
            st.session_state[k] = st.session_state[k]
    if view == "All stocks":
        _scan(day)
        return
    if view == "Scores":
        _render_signals_tab(day)
        return
    stock = view == "Stock futures"
    opts = cached_futures_universe(day)["stock" if stock else "index"]
    if not opts:
        st.info(f"No {'stock' if stock else 'index'} futures for {day:%d %b %Y}.")
        return
    key = "fa_stock" if stock else "fa_index"
    if st.session_state.get(key) not in opts:
        st.session_state[key] = "RELIANCE" if stock and "RELIANCE" in opts else opts[0]
    a, b_ = st.columns([1, 2.4], vertical_alignment="bottom")
    symbol = a.selectbox("Stock" if stock else "Index", opts, key=key,
                         format_func=lambda s: s if stock else _name(s))
    span = b_.segmented_control("Sessions", ["cycle", 5, 10, 20, 40], default=10, key="fa_span",
                                format_func=lambda x: "this cycle" if x == "cycle" else f"last {x}",
                                help="This cycle = the sessions since the previous monthly expiry.") or 10
    b = cached_futures_board(day, symbol)
    if not b:
        st.info("No open futures positions on this session.")
        return
    _headline(b)
    _plain_words(b)
    days = sorted({*b["hist"]["trade_date"], *b["missing"]})
    days = [d for d in days if b["cycle_start"] is not None and d >= b["cycle_start"]] or days[-1:] \
        if span == "cycle" else days[-int(span):]
    _flow(b, days)
    _price_action(b, days)
    _money_box(b, stock)
    _months(b)
    _roll(b)
    _carry(b, days)
    _caveat(b)


# ── header ──────────────────────────────────────────────────────────────────────────────
def _headline(b: dict) -> None:
    n = b["hist"].iloc[-1]
    chg = n["spot"] - n["prev"]
    with st.container(horizontal=True):
        st.metric(_name(b["symbol"]), _n(n["spot"], ",.2f"),
                  f"{chg:+,.2f} ({chg / n['prev'] * 100:+.2f}%)" if np.isfinite(chg) else None,
                  help="Official close against the previous close.")
        st.metric(f"Future {n['expiry']:%d %b}", _n(n["px"], ",.2f"),
                  f"{n['d_px']:+,.2f}" if np.isfinite(n["d_px"]) else None,
                  help="Nearest month that does not expire today; change on the same contract. "
                       "Blank when it did not trade.")
        st.metric("OI, all months", _n(n["oi"]),
                  f"{n['d_oi']:+,.0f} ({n['d_oi_pct']:+.1f}%)" if np.isfinite(n["d_oi_pct"]) else None,
                  delta_color="off", help="Open contracts in every listed month together, so the "
                  "monthly roll does not look like closing or opening.")
        st.metric("Who", f"{_dot(n['lean'])} " + {"Quiet": "quiet", "Unclear": "unclear", "Roll": "expiry"}.get(
                      n["state"], _WORD[n["state"]]),
                  help="Price × OI, all months: long build = price up, OI up · short build = price "
                       "down, OI up · covering = price up, OI down · unwinding = price down, OI down.")
        st.metric("Carry", f"{n['carry']:+.1f}%" if np.isfinite(n["carry"]) else "—",
                  f"{n['carry_pts']:+,.1f} pts" if np.isfinite(n["carry_pts"]) else None,
                  delta_color="off", help="Next month ÷ near month, per year. Both months trade at "
                  "the same time, so this is cleaner than future minus index.")
        st.metric("Rolled", f"{n['rolled']:.0%}" if np.isfinite(n["rolled"]) else "—",
                  help="Share of all OI already outside the month that expires next.")


def _plain_words(b: dict) -> None:
    h, n, t = b["hist"], b["hist"].iloc[-1], b["today"]
    nm, out, flags = _name(b["symbol"]), [], []
    d_pct = 100 * n["d_px"] / (n["px"] - n["d_px"]) if np.isfinite(n["d_px"]) else np.nan
    mean = {"Long build-up": "new longs were the keener side", "Short build-up": "new shorts were the keener side",
            "Short covering": "shorts closing was the keener side", "Long unwinding": "longs closing was the keener side",
            "Quiet": "positions hardly changed", "Unclear": "the side cannot be told",
            "Roll": "expiry settlement, no word for it"}[n["state"]]
    if np.isfinite(n["d_oi"]):
        out.append(f"**Today:** {_dot(n['lean'])} {mean} — future {_n(d_pct, '+.2f')}%, open contracts "
                   f"{n['d_oi']:+,.0f} ({_n(n['d_oi_pct'], '+.1f')}%), all months together.")
    c = b["cycle"]
    if c and c["sessions"] > 1:
        out.append(f"**This cycle** (since {c['start']:%d %b}, {c['sessions']} sessions): price {c['px_pct']:+.1f}%, "
                   f"open contracts {c['oi_pct']:+.1f}% → {_dot(fb.lean_of(c['state']))} "
                   f"{_WORD[c['state']].lower().replace('·', 'nothing out of the ordinary').replace('?', 'side unclear')}"
                   + (f". Open contracts grow through every cycle: {c['usual']:+.1f}% is usual by this session, and the "
                      "word is judged against that." if np.isfinite(c["usual"]) else "."))
    if np.isfinite(b["rank"]):
        hot = b["rank"] >= fb.RANK_HOT
        out.append(f"**Size:** today's change in open contracts is bigger than {b['rank']:.0%} of the last "
                   f"{fb.RANK_N} sessions (expiry days left out)" + (" — ⚡ unusual. Size is not direction." if hot else "."))
    if np.isfinite(n["carry"]):
        past = h["carry"].iloc[:-1].dropna().tail(60)
        rel = (f", higher than {(past < n['carry']).mean():.0%} of the last {len(past)} sessions" if len(past) >= 20 else "")
        out.append(f"**Carry:** the next month costs {n['carry']:+.1f}% a year over the near one{rel}."
                   + (" The next month is CHEAPER: look for a dividend before calling it fear." if n["carry"] < 0 else ""))
    if len(t):
        left = int(t["left"].iloc[0])
        q = b["curve"]
        q = q[q["left"] == left]
        line = (f"**Roll:** the {t['expiry'].iloc[0]:%d %b} contract settled at this close; {n['rolled']:.0%} of positions "
                "were already in later months" if left == 0 else f"**Roll:** {_left(left)} on the {t['expiry'].iloc[0]:%d %b} "
                f"contract; {n['rolled']:.0%} of positions are already in later months")
        if len(q) and q["n"].iloc[0] >= 4:
            lo, mid, hi = (float(q[x].iloc[0]) for x in ("lo", "mid", "hi"))
            word = "faster than usual" if n["rolled"] > hi else "slower than usual" if n["rolled"] < lo else "about normal"
            line += f" (normal at this point {mid:.0%}: {word})"
        out.append(line + ".")
    if bool(n["is_expiry"]):
        flags.append("expiry day: the old contract and its replacement are both counted" + (
            " (open contracts 'rose' on 92% of Nifty's and 76% of Bank Nifty's expiry days), so no word is given"
            if b["inst"] == "FUTIDX" else ""))
    if b["adjusted"]:
        flags.append(f"split / bonus / demerger / rights on {b['adjusted']:%d %b}: history starts there (other units before)")
    if b["missing"]:
        flags.append("no F&O file for " + ", ".join(f"{x:%d %b}" for x in b["missing"][-3:]))
    if n["vol"] < (1000 if b["inst"] == "FUTIDX" else 100):
        flags.append(f"thin: {n['vol']:,.0f} contracts traded, so the words are unreliable")
    if not b["lot"]:
        flags.append("lot size could not be read: OI is in shares")
    if not n["spot_ok"]:
        flags.append("the stored close and the future disagree by more than 6%: basis not shown")
    with st.container(border=True):
        other = sorted({(e, l) for e, l in (b.get("lots") or {}).items()
                        if l and b["lot"] and l != b["lot"] and e >= pd.Timestamp(b["day"])})
        st.markdown(f"**In plain words** — {nm} futures after the close of {b['day']:%a %d %b %Y}"
                    + (f" · lot {b['lot']:,}" if b["lot"] else "")
                    + (" (" + ", ".join(f"{e:%b}" for e, _ in other) + f": {other[0][1]:,}, revised — all-months "
                       f"figures stay in {b['lot']:,}-share lots so the roll does not move them)" if other else ""))
        st.markdown("\n".join(f"- {x}" for x in out) or "- Nothing to compare with yet.")
        if flags:
            st.markdown(" · ".join(f":orange[⚠ {f}]" for f in flags))
        st.caption("Description of positions, not a forecast. OI is in contracts (lots). Every contract has "
                   "a long and a short: the words say which side the price suggests was the keener one.")


# ── session by session ──────────────────────────────────────────────────────────────────
def _flow(b: dict, days: list) -> None:
    h = b["hist"][b["hist"]["trade_date"].isin(days)].copy()
    blk = {d: f"{d:%d %b}" for d in days}
    h["blk"] = h["trade_date"].map(blk)
    x = alt.X("blk:O", title=None, sort=list(blk.values()), scale=alt.Scale(domain=list(blk.values())),
              axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap=True))
    with st.container(border=True):
        st.markdown("#### Who did what, session by session")
        _price_strip(b, h, x)
        # picker first, today's table next, the backtest box under it (drawn into its own slot)
        pick_slot, live, bt = st.container(), st.container(), st.container()
        with pick_slot:
            _backtest(b, box=bt)
        with live:
            _stance(b)
        with st.expander("Session-by-session grid — one word per month per session"):
            _grid(b, h, days, blk, x)
            st.markdown(":green-background[ helps it UP ] &nbsp; :red-background[ pushes it DOWN ] &nbsp; "
                        ":gray-background[ no clear effect ]")
            st.caption("**Long build** (LB) = price up, OI up · **Short build** (SB) = price down, OI up · "
                       "**Covering** (SC) = shorts buying back · **Unwinding** (LU) = longs selling out. "
                       f"**roll** (r) = near month emptying while the next fills, within {fb.ROLL_SESSIONS} sessions "
                       "of expiry: no view in it. '·' = OI changed under 0.5%, '?' = price flat or the month did not "
                       "trade on both days. ALL MONTHS is the row to read; hover a cell for the numbers.")
        # the two open-interest charts are ~650 px of detail under the table: folded away by default,
        # and once opened they scroll in their own box so the page below stays in reach
        with st.expander("Open interest, session by session — contracts added or cut · open contracts by month",
                         expanded=False):
            with st.container(height=460, border=False):
                drew = _oi_bars(h, x)
                drew = _oi_level(b, days, blk, x) or drew
                if not drew:
                    st.caption("No open-interest change in the file for these sessions.")


# ── month by month: the Commodity Market stance table, one row per month ───────────────────
_THIN = 250              # contracts: below it a % or a rank is arithmetic, not positioning (the commodity board's floor)
_ST_TINT = {"▲ LONG": "background-color:#1f6f43;color:#fff", "▼ SHORT": "background-color:#7a2a2a;color:#fff",
            # the 5-session read: muted, it is a description with no tested edge, not a stance
            "▲ up": "background-color:rgba(31,111,67,0.35)",
            "▼ down": "background-color:rgba(122,42,42,0.45)"}
# FLAT on Index Performance: sky blue, so a FLAT cell reads as a state, not as "no colour = no data"
FLAT_BG = "background-color:rgba(148,163,184,0.18)"      # muted slate: FLAT recedes, green / red stand out
# Index Performance: brighter green / red, so a side reads at a glance beside the muted FLAT
UP_BRIGHT, DOWN_BRIGHT = "#16a34a", "#dc2626"
# whole-cell fills a touch see-through: a solid fill paints over the grid lines and stacked cells merge
UP_CELL, DOWN_CELL = "rgba(22,163,74,0.70)", "rgba(220,38,38,0.70)"
IP_TINT = {"▲ LONG": f"background-color:{UP_CELL};color:#fff", "▼ SHORT": f"background-color:{DOWN_CELL};color:#fff",
           "■ FLAT": FLAT_BG}
_OPT_CHIP = {"bullish": "▲ BULLISH", "bearish": "▼ BEARISH", "balanced": "◆ BALANCED", "quiet": "· QUIET",
             "no data": "—"}


def _opt_cell(word, fut_cell: str) -> str:
    """The options word for one futures row, with whether it sits on the futures row's side."""
    chip = _OPT_CHIP.get(word, "—") if isinstance(word, str) else "—"
    o = {"bullish": 1, "bearish": -1}.get(word)
    f = 1 if str(fut_cell).startswith("▲") else -1 if str(fut_cell).startswith("▼") else 0
    if o and f:
        chip += " · same side" if o == f else " · other side"
    return chip


_OI_TINT = {"long build-up": "color:#4ade80", "short build-up": "color:#f87171"}
_ST_HELP = {
    "Month": "NEXT 1–2 DAYS = the last 5 sessions of the whole book (price × open interest against its usual "
             "path) and, in Pressure, how often the next 2 sessions ROSE after the same pattern before (same kind of "
             "book, same side of the trend, outcomes known by that date), next to how often they rose on ANY day — "
             "the gap between the two is all the pattern adds. 'no real difference' / 'stands out' compares the "
             "pattern with the same day's other books, counted in market DAYS (stocks move together, so 24,000 "
             "stock-days are a few hundred independent days); 'stands out' needs |t| of 3. Tested on NSE 2022-26: it does not call "
             "the next 1-2 days (47-51% either way; 'trend LONG but last 5 days bearish' fell next only 48% of the time "
             "on stocks, 45% on indices). Read it as what positions did, not what comes next. "
             "On this row the stance cell names WHO: new longs / new shorts (open interest rising) or longs closing / "
             "shorts closing (falling); Held for = sessions the same side has shown; Pressure first gives the chance the "
             "SAME side still shows 2 sessions on — measured, walk-forward AUC 0.75 index / 0.72 stocks, calibrated. "
             "It rests mostly on window arithmetic: the 2 oldest of the 5 sessions leave the read next, and their "
             "moves are known; a read built on old days fades, one built on recent days holds. How long it has "
             "shown, and closing vs opening, added almost nothing. It is how long the READ lasts, NOT where price "
             "goes: the next 2 sessions went the read's way 50% (index) / 50% (stocks), no feature passed "
             "(scripts/study_lean_strength.py). "
             "ALL MONTHS = every listed month together (the roll moves positions between months, so this "
             "row never mistakes it for closing). near / next / far = each contract on its own, with the sessions "
             "left to its expiry. A month that settled at this close is gone: near is the one after it, and the new "
             "far month lists the session after.",
    "Traded value ₹ Cr/day": "Median of the month's own last 21 sessions (fewer if it is younger), so an "
                             "expiry spike or a half-day does not set it. The far month is usually thin: its words "
                             "rest on few trades.",
    "Trend stance": "The commodity board's rule, unchanged: the 21-session move, z-scored against its own "
                    "trailing year; beyond ±0.25σ it is LONG or SHORT, inside it FLAT. The move is chained from one "
                    "contract's own closes, so the roll is never counted as a move. On sessions a stock had no "
                    "futures (before it joined F&O, or a spell out of it) the stock's own cash closes, adjusted for "
                    "splits and bonuses, stand in, so a new entrant has a stance from its first day. DESCRIPTION, NOT "
                    "ADVICE: on NSE futures 2022-26 following it earned nothing (pooled −1.0%/yr, t −0.4), and index "
                    "futures went the other way (−5.6%/yr, t −1.8). The colour is the side, not a verdict.",
    "Stance held for": "Sessions the current label has stood, and the session it appeared. A LONG → FLAT → LONG "
                       "path is two runs. '>' = the run reaches the start of the record or a stretch the rule could not read, so it is older than shown. Labels change about "
                       "44 times a year per symbol; at the median a LONG run lasts 3 sessions, SHORT 4, FLAT 2.",
    "Pressure behind it": (
        "**Chance this stance is still the same 10 sessions from now**: how LONG the label lasts, not how "
        "strong the market is.\n\n"
        "| Word | Pressure | Still the same 10 sessions later | Sessions it usually has left |\n"
        "|---|---|---|---|\n"
        "| firm | 80% + | 85 in 100 | about 17 |\n"
        "| holding | 65–80% | 69 in 100 | about 11 |\n"
        "| fading | 50–65% | 56 in 100 | about 7 |\n"
        "| near the flip | under 50% | 41 in 100 | about 4 |\n\n"
        "**Low** = the move is only just past the LONG / SHORT line and shrinking: the label will likely turn "
        "FLAT soon (not SHORT). **Not a buy / sell signal.** (NSE 2022-26, tested on unseen years)\n\n"
        "**On the next 1–2 days row** it is the chance the SAME 5-session side still shows 2 sessions on (same "
        "words, a 2-session horizon), then the price base rate. Hover Month for how it was tested."),
    "Since the flip": "What the stance has done since it appeared: the month's own return from the session "
                      "after the flip, signed by the side. 'working' = the move went the stance's way. A record, "
                      "not evidence about what comes next.",
    "What changed today": "Flags, each against this symbol's own history at the same point of the month. "
                          "Measured on NSE: a turnover day ≥2σ above usual was followed by a week 1.13× the "
                          "symbol's normal move against 0.95× otherwise (t +4.8, stable in 2022-24 and 2025-26) — "
                          "SIZE, never direction, and STOCKS ONLY: index futures had 71 such days and no effect. "
                          "Volatility already expanding: 1.11× (t +2.2). A week-long turnover run (t +1.5) and open "
                          "interest's biggest 5% of days (t +1.7) measured nothing: they say what happened, no more. "
                          "Each day's open-interest change is scaled by its usual size at that point of the roll, so "
                          "the roll and expiry days do not crowd the list.",
    "What OI says": "Price × open interest. A month's own OI rises and falls with the calendar — it fills as the one "
                    "before it expires and empties into its own expiry — so its OI is judged against what this "
                    "symbol's previous 8 contracts held at the SAME point of the roll cycle, and the % beside it is "
                    "that excess. ALL MONTHS and near: the change over 21 sessions. next and far ('since listed'): "
                    "the level against the usual level, which is the money that arrived since the month listed — "
                    "their earlier weeks are a thin far-month book whose ratios swing wildly. "
                    "'as usual' = within 5% of it. Agrees / disagrees = with the stance. Description only: on NSE "
                    "the OI leg adds nothing to the price leg (t −0.3 / +1.0 / +1.2 at 5 / 10 / 21 sessions).",
    "OI vs previous session": "This session's change in contracts (each month in its own lot), the price × OI "
                              "word, and how big the change is against this point of the month in the last 120 "
                              "sessions. Expiry day: the settling month and its replacement are counted together, "
                              "so no word.",
}


_JOIN_MONTH = (
    "**ALL MONTHS** = every listed month together (the roll moves positions between months, so this row never "
    "mistakes it for closing). **near / next / far** = each contract on its own, with the sessions left to its "
    "expiry; a month that settled at this close is gone and near is the one after it. **next 1–2 days** = the last 5 sessions of the whole book, price × open interest: new longs / new "
    "shorts (open interest rising) or longs / shorts closing (falling). Tested on NSE 2022-26 it does not call the "
    "next 1-2 days (47-51% either way): what positions did, not what comes next.")
_JOIN_HELP = (
    f"**Left of | :** {_ST_HELP['Stance held for']}\n\n**Right of | :** "
    + _ST_HELP["Pressure behind it"].split("**On the next 1–2 days row**")[0]
    + "**On the next 1–2 days row** it is the chance the same side still shows **2 sessions** on (AUC 0.75).\n\n"
    "No percentage = FLAT, no clear side, or too few readings.")


def _st_cells(r, b: dict) -> dict:
    lot = (b.get("lots") or {}).get(pd.Timestamp(r["expiry"])) if r["slot"] != "all" else None
    lot = lot or b.get("lot")
    unit = "contracts" if lot else "shares"
    div = float(lot or 1)
    e = pd.Timestamp(r["expiry"])
    month = "ALL MONTHS" if r["slot"] == "all" else \
        f"{r['slot']} · {e:%d %b} · {_left(int(r['left']))}"
    tv = f"₹{r['turn_cr']:,.0f} Cr" if np.isfinite(r["turn_cr"]) else "—"
    if r["slot"] != "all" and r["turn_days"] < 21:
        tv += f" ({r['turn_days']} sessions)"
    stance = fs.STANCE_CHIP.get(r["stance"], "—")
    if r["stance"] == "no data":
        held = "—"
    else:
        held = (f"{'>' if r['censored'] else ''}{r['sessions']} session{'s' if r['sessions'] != 1 else ''}"
                f" · since {pd.Timestamp(r['flip']):%d %b}")
    pr = r["pressure"]
    press = f"{pr:.0%} · {r['press_word']}" if np.isfinite(pr) else (
        "—" if r["stance"] in ("flat", "no data") else "— · too few readings yet")
    if r["stance"] in ("long", "short") and np.isfinite(r["worked"]):
        w = r["worked"]                      # under 0.05% either way reads as nothing yet, not a verdict
        since = f"{r['since'] * 100:+.1f}% · {'working' if w > 5e-4 else 'against' if w < -5e-4 else 'flat so far'}"
    elif r["stance"] == "flat":
        since = f"{r['since'] * 100:+.1f}% · no side"
    else:
        since = "—"
    # a book of a few hundred contracts moves by hundreds of percent on a handful (Nifty Next 50's
    # next month: 31 contracts read +675% "unusually large"): counts only, no %, no rank, no flags
    # Counts from the file's OWN units that day: the panel rescales OI before a split into today's
    # shares, and the lot on a back date is that date's lot (HDFCBANK before its Aug-2025 bonus
    # read twice its contracts).
    oi_s, d_s = r["oi_raw"], r["d_oi_raw"]
    oi_c = oi_s / div if lot else np.nan
    prev_c = (oi_s - d_s) / div if lot and np.isfinite(d_s) else np.nan
    thin = np.isfinite(oi_c) and max(oi_c, prev_c if np.isfinite(prev_c) else 0) < _THIN
    dead = not (r["turn_cr"] >= 1)
    # size flags on a book this thin or this untraded are arithmetic: only the calendar ones stay
    size = ("turnover", "open interest", "volatility")
    flags = [f for f in r["changed"] if not ((thin or dead) and f.startswith(size))]
    changed = " · ".join(flags) if flags else "nothing unusual"
    if thin:
        changed += " · thin book"
    if r["oi_label"] == "—":
        says = "—" if r["slot"] == "all" or r["age"] >= fs.MIN_AGE else "just listed"
    else:
        ex = np.expm1(r["oi_ex"]) * 100
        word = "above" if ex > 0 else "under"
        says = r["oi_label"] + (f" · {r['oi_agree']}" if r["oi_agree"] != "—" else "")
        says += f" · OI {abs(ex):.0f}% {word} usual" if abs(ex) >= 0.5 else " · OI at usual"
        if r["slot"] in ("next", "far") or (r["slot"] == "near" and (r["oi_w"] < 21 or r["oi_chg"] > np.log(10))):
            says += " (since listed)"
    if thin and r["oi_label"] != "—":
        says = f"book too small ({oi_c:,.0f} contracts)"
    if not np.isfinite(d_s):
        day = "—"
    elif thin:
        day = f"{d_s / div:+,.0f} contracts · book too small for a %"
    else:
        n = d_s / div
        day = (f"{r['d_oi_pct'] * 100:+.1f}% ({n:+,.0f})" if np.isfinite(r["d_oi_pct"]) else f"{n:+,.0f} {unit}")
        if r["day_word"] not in ("side unclear",):
            day += f" · {r['day_word']}"
        if np.isfinite(r["d_rank"]) and not r["settle"] and r["left"] > 0 and r["day_word"] != "roll":
            day += " · unusually large" if r["d_rank"] >= 0.95 else " · above normal" if r["d_rank"] >= 0.80 else ""
    return {"Month": month, "Traded value ₹ Cr/day": tv, "Trend stance": stance, "Stance held for": held,
            "Pressure behind it": press, "Since the flip": since, "What changed today": changed,
            "What OI says": says, "OI vs previous session": day}


def _block_color(v: str) -> str:
    """Block colour on Index Performance: ▲ green, ▼ red, ■ / ◆ muted slate, anything else faint grey."""
    t = str(v).strip()
    return UP_BRIGHT if t.startswith("▲") else DOWN_BRIGHT if t.startswith("▼") else \
        "rgba(148,163,184,0.24)" if t[:1] in ("■", "◆") else "rgba(128,128,128,0.10)"


FUT_HP, OPT_HP = "Futures stance held for | pressure", "Options stance held for | pressure"
OPT_ST = "Options stance"
LEVELS = "Support | Resistance"
# Index Performance: default CSS px, as the user set them by dragging (23 Dec 2026; their screen is at 125%, so
# a screenshot measures 1.25x these); together under the 1,084 px box, so both
# stances and both held-fors are on screen before the table scrolls
_IP_W = {"Month": 188, "Traded value ₹ Cr/day": 134, "Futures stance": 150, FUT_HP: 204, OPT_ST: 190, OPT_HP: 212,
         LEVELS: 170}


def _held_press(held: str, press: str) -> str:
    """'7 sessions · since 14 Dec | 56%' from the two cells: the run and the percentage, nothing else."""
    h = re.match(r">?\d+ sessions? · since \d+ \w+", str(held))
    p = re.match(r"\d+%", str(press))
    return "—" if h is None else h.group() + (f" | {p.group()}" if p else "")


def _stance(b: dict, backtest: bool = False, opts: dict | None = None, opts_help: str | None = None,
            joined: bool = False, opts_held: dict | None = None, opts_held_help: str | None = None,
            levels: dict | None = None, levels_help: str | None = None) -> None:
    """The month-by-month table. `opts` (Index Performance) adds the options' "Positions say" per row:
    keys "all" (whole book), "short" (the 1-2 day row) and each expiry as a normalised Timestamp;
    `opts_held` = the same keys -> 'held for | pressure' text; `levels` = the same keys -> 'support | resistance'. `joined` = the futures' held-for and
    pressure in one column (Index Performance, with or without `opts`)."""
    latest = cached_fno_latest()
    if latest is None:
        return
    t = cached_stance_board(b["day"], b["symbol"], latest)
    st.markdown(f"**Month by month — trend stance** · {_name(b['symbol'])} after the close of {b['day']:%d %b %Y}")
    if t is None or t.empty:
        st.caption("No row for this session: the newest F&O file is still being read into the table — try again in "
                   "a few minutes." if b["day"] > latest else
                   "No futures rows for this symbol on this session in the stance record.")
        return
    rows = [_st_cells(r, b) for _, r in t.iterrows()]
    lean = cached_lean_row(b["day"], b["symbol"], latest)
    if lean is not None and rows:
        rows.insert(1, _lean_cells(lean, b, t))
    if opts is not None:
        keys = ["all" if r["slot"] == "all" else pd.Timestamp(r["expiry"]).normalize() for _, r in t.iterrows()]
        if lean is not None and len(keys):
            keys.insert(1, "short")
        out = []
        for row, k in zip(rows, keys):
            d = {}
            for c, v in row.items():
                d[c] = v
                if c == "Pressure behind it":               # futures' pair first, then the options' pair
                    d[OPT_ST] = _opt_cell(opts.get(k), row["Trend stance"])
                    if opts_held is not None:
                        d[OPT_HP] = opts_held.get(k, "—")
                    if levels is not None:
                        d[LEVELS] = levels.get(k, "—")
            out.append(d)
        rows = out
    if joined:                      # Index Performance: next 1-2 days, near, next, far, then the whole book
        rows = sorted(rows, key=lambda x: x["Month"] == "ALL MONTHS")
    rows = pd.DataFrame(rows)
    help_ = dict(_ST_HELP)
    stc = "Trend stance"
    if opts is not None:
        # beside the options' word, say whose stance it is (Futures page: futures only, name kept)
        ren = {"Trend stance": "Futures stance", "Stance held for": "Futures stance held for"}
        rows = rows.rename(columns=ren)
        help_ = {ren.get(c, c): h for c, h in help_.items()}
        stc = ren[stc]
    if joined:
        hc = "Stance held for" if opts is None else "Futures stance held for"
        rows[hc] = [_held_press(h, p) for h, p in zip(rows[hc], rows["Pressure behind it"])]
        rows = rows.drop(columns="Pressure behind it").rename(columns={hc: FUT_HP})
        help_.pop(hc)
        help_.pop("Pressure behind it")
        rows["Month"] = rows["Month"].str.replace("read on the last 5 sessions", "last 5 sessions")
        help_ |= {"Month": _JOIN_MONTH, FUT_HP: _JOIN_HELP, OPT_HP: opts_held_help or "",
                  LEVELS: levels_help or ""}
    cfg = {c: st.column_config.TextColumn(c, help=h, width=_IP_W.get(c) if joined else None)
           for c, h in help_.items() if c in rows}
    if opts is None:
        sty = rows.style.map(lambda v: _ST_TINT.get(str(v).split(" · ")[0], ""), subset=[stc])
    else:
        # Index Performance: stance and options as coloured blocks inside plain cells (a whole-cell fill
        # paints over the grid lines, and stacked red cells merge into one slab)
        help_[OPT_ST] = opts_help or ""
        for c in (stc, OPT_ST):
            vals = [str(v) for v in rows[c]]
            uniq = list(dict.fromkeys(vals))
            rows[c] = [[v] for v in vals]
            cfg[c] = st.column_config.MultiselectColumn(c, help=help_.get(c), options=uniq, width=_IP_W.get(c),
                                                        color=[_block_color(v) for v in uniq])
        sty = rows.style
    sty = sty.map(lambda v: _OI_TINT.get(_oi_lead(v), ""), subset=["What OI says"])
    st.dataframe(sty, hide_index=True, width="stretch", column_config=cfg)
    notes = []
    al = t[t["slot"] == "all"]
    left_fno = len(al) > 0 and bool(al["settle"].iloc[0]) and pd.isna(al["expiry"].iloc[0])
    if left_fno:
        notes.append("its last contract settled at this close and no later month is listed: the stock has left F&O")
    elif (t["stance"] == "no data").all():
        notes.append(f"no stance yet: the rule needs about {fs.WARMUP} sessions of price history (futures, or for a "
                     "stock the cash price before it joined F&O) — this symbol has fewer")
    if len(al) and int(al["cash_n"].iloc[0]) > 0 and al["stance"].iloc[0] != "no data":
        since = al["f_since"].iloc[0]
        notes.append(f"in F&O only since {pd.Timestamp(since):%d %b %Y}" if pd.notna(since) else "new to F&O")
        notes[-1] += (f": {int(al['cash_n'].iloc[0])} of the {fs.CASH_BACK} daily returns the stance rests on are the stock's "
                      "CASH price (adjusted for splits and bonuses) — same rule, futures data replaces it day by day")
    far = t[t["slot"] == "far"]
    if len(far) and len(t[t["slot"] == "all"]) and far["stance"].iloc[0] != t.loc[t["slot"] == "all", "stance"].iloc[0]:
        notes.append("the far month reads differently from the whole book — it trades thinly, so its closes lag")
    if len(al) and bool(al["settle"].iloc[0]) and not left_fno:
        gone = b["today"]["expiry"].iloc[0] if len(b["today"]) else None
        head = f"the {gone:%d %b} contract" if gone is not None and gone <= pd.Timestamp(b["day"]) else "the old near month"
        notes.append(f"{head} settled at this close and is out of the month rows"
                     + ("" if len(far) else "; the new far month lists next session"))
    if t["stale"].any():
        notes.append("the symbol was out of F&O inside the window: those rows say nothing")
    if b.get("adjusted"):
        notes.append(f"units changed on {b['adjusted']:%d %b}: open interest before it is rescaled, that session's "
                     "change is not quoted")
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))
    if backtest:
        return
    with st.expander("How to read this table", icon=":material/info:"):
        st.caption("**Description of the month, not a call.** The stance is the commodity board's trend rule; on NSE "
                   "futures 2022-26 following it earned nothing (pooled −1.0%/yr, t −0.4; index futures −5.6%/yr, the "
                   "wrong way). Pressure is the one measured column: how LONG the label tends to last (AUC 0.69), not how "
                   "far price goes. A turnover flag on a stock means a bigger week either way. Hover a column title for its full "
                   "definition and the numbers behind it.")


# ── backtest: the table on a past date, and what happened after it ────────────────────────
_BT_KEY = "fa_bt_day"
_BT_FIRST = date(2022, 1, 3)          # first session in the F&O record


def _pct(v) -> str:
    return f"{v * 100:+.1f}%" if v is not None and np.isfinite(v) else "—"


def _chip(s) -> str:
    return fs.STANCE_CHIP.get(s, "—") if s else "—"


def _backtest(b: dict, key: str = _BT_KEY, box=None):
    """The backtest picker and its tables; returns the session it snapped to (None = no pick).
    `box` = a container for the tables (the caller puts it under today's table); None = right here."""
    day = b["day"]
    hi = day - timedelta(days=1)
    # a stored pick outside today's range (the sidebar date moved back) would make the widget raise
    v = st.session_state.get(key)
    if v is not None and not (_BT_FIRST <= v <= hi):
        st.session_state[key] = None
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    pick = c1.date_input(
        "Backtest date", value=None, min_value=_BT_FIRST, max_value=hi, key=key, format="DD/MM/YYYY",
        help="Pick a past date. You get this table exactly as it read after that day's close (only data known "
             "then), and what each month's label and price did afterwards, up to the close of the trading date "
             "in the sidebar. Clear the box to hide it.")
    if pick is None:
        c2.caption(f"Pick a past date to see what this table said then, and what happened after it up to "
                   f"{day:%d %b %Y}.")
        return
    latest = cached_fno_latest()
    panel = cached_stance_panel(latest) if latest else None
    if panel is None or panel.empty:
        c2.caption("The stance record is not loaded yet.")
        return
    # the stance record files a renamed company under its LATEST name (TATAMOTORS -> TMPV); the bhavcopy
    # of the backtest date under the name it had then. Panel reads use the one, the board the other.
    from src.dashboard.cache.queries import panel_symbol, symbol_on
    psym = panel_symbol(b["symbol"], latest)
    d0 = fs.session_on_or_before(panel, psym, pick)
    if d0 is None:
        c2.caption(f"{_name(b['symbol'])} had no futures on or before {pick:%d %b %Y}.")
        return
    d0d = d0.date()
    snapped = f" (you picked {pick:%a %d %b}: no session that day, so the one before)" if d0d != pick else ""
    try:
        b0 = cached_futures_board(d0d, symbol_on(psym, d0d, latest))
    except Exception:                                                  # noqa: BLE001 - board still renders
        b0 = None
    said = cached_stance_board(d0d, psym, latest)
    with (box if box is not None else st.container()).container(border=True):
        st.markdown(f"#### Backtest · {d0:%a %d %b %Y} → {day:%a %d %b %Y}")
        if snapped:
            st.caption(snapped.strip(" ()").capitalize() + ".")
        if b0 is None or said is None or said.empty:
            st.caption(f"No stance row for {_name(b['symbol'])} on {d0:%d %b %Y}.")
            return d0d
        st.markdown("**1 · What the table said then**")
        _stance(b0, backtest=True)
        _next_tables(psym, d0, day, said, panel)
    return d0d


def _next_tables(symbol: str, d0, day, said: pd.DataFrame, panel: pd.DataFrame) -> None:
    """'What happened next': each month row of the board on d0, replayed up to `day`."""
    rep = fs.replay(panel, symbol, d0, day, said)
    if rep.empty or int(rep["after"].max()) == 0:
        st.caption("No sessions on record after that date yet.")
        return
    n = int(rep.loc[rep["slot"] == "all", "after"].iloc[0]) if (rep["slot"] == "all").any() else int(rep["after"].max())
    st.markdown(f"**2 · What happened next** — {n} session{'s' if n != 1 else ''} after the close of {d0:%d %b}")
    rows = pd.DataFrame([_bt_cells(r, d0) for r in rep.itertuples()])
    tint = {True: "background-color: rgba(38,166,91,0.30)", False: "background-color: rgba(229,57,53,0.30)",
            "mixed": "background-color: rgba(255,193,7,0.25)"}
    held = ["mixed" if (h is not None and bool(h) and np.isfinite(f) and f <= fs.PRESS_H) else
            (None if h is None else bool(h)) for h, f in zip(rep["held10"], rep["flip_n"])]
    sty = rows.style.apply(lambda col: [tint.get(h, "") for h in held], subset=["Still the same 10 sessions later?"])
    sty = sty.map(lambda v: _ST_TINT.get(str(v).split(" · ")[0], ""), subset=["Said then"])
    st.dataframe(sty, hide_index=True, width="stretch", column_config={
        c: st.column_config.TextColumn(c, help=h) for c, h in _BT_HELP.items()})
    al = rep[rep["slot"] == "all"]
    if len(al):
        st.markdown(_bt_story(al.iloc[0], d0, day))
    notes = []
    gp = [f"{r.slot} {r.gaps}" for r in rep.itertuples() if r.gaps]
    if gp:
        notes.append("sessions with no usable price (untraded month or an ex-date), counted as no move: "
                     + ", ".join(gp))
    if rep["units"].any():
        notes.append("a split / bonus / demerger inside the window: that session is not counted, the rest is "
                     "on one share basis")
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in dict.fromkeys(notes)))
    with st.expander("How to read the backtest", icon=":material/info:"):
        st.caption(
            "**How to read it.** The label is only known at the close, so the trade is close-to-close: in at the "
            "close of the backtest date, out at the close of the session the label changed (or the latest date if "
            "it never did). A month row follows its slot: when that contract expires it rolls into the next one, "
            "the way you would. Returns are gross — before brokerage, taxes and slippage (about 0.04% a round trip "
            "on index futures, 0.10% on stocks). Over long windows the futures move trails the cash price by the "
            "carry a holder pays (roughly 6-7% a year): that is the real futures result. **One date is one "
            "example, not proof:** a 70% pressure means about 3 in 10 such labels DO change. The tested numbers "
            "are in the Pressure hover (156,860 readings); following the label itself earned nothing over 2022-26.")


_BT_HELP = {
    "Month": "The month row as it stood on the backtest date. 'rolled' = its contract expired inside the window and "
             "the row moved to the next one, as a trader rolling that month would.",
    "Said then": "The trend stance and the pressure on the backtest date — exactly what the table showed after that "
                 "day's close, computed only from data up to that day.",
    "Still the same 10 sessions later?": "What Pressure was forecasting: is the label the same 10 sessions on? Green = "
                                         "yes, red = no, yellow = same on the day but it flipped and came back in "
                                         "between (counts as yes for the forecast, not for a trade). One case cannot prove a percentage — a 70% call is wrong 3 "
                                         "times in 10 by design.",
    "How long the label lasted": "Sessions the label stayed after the backtest date, and what it turned into. "
                                 "'still' = it has not changed up to the latest date.",
    "Trading the label": "In at the close of the backtest date on the label's side, out at the close of the session "
                         "it changed (or the latest date). Gross, before costs. FLAT has no side: the price move is "
                         "shown instead.",
    "Best · worst on the way": "The best and the worst point of that trade, on the label's side, at any close inside "
                               "it. The worst is the drawdown you would have had to sit through.",
    "Price 10 sessions later": "The month's own price move over the 10 sessions after the backtest date (rolled "
                               "at expiry, never across two contracts).",
    "By the latest date": "Price move from the backtest date to the latest date, and the label now.",
}


def _bt_cells(r, d0) -> dict:
    if r.slot == "all":
        month = "ALL MONTHS"
    else:
        e0 = pd.Timestamp(r.expiry0)
        month = f"{r.slot} · {e0:%d %b}"
        later = [e for e in r.expiries if e != e0]
        if len(later) == 1:
            month += f" → rolled to {later[0]:%d %b}"
        elif later:
            month += f" → rolled {len(later)}× (now {later[-1]:%d %b %y})"
    side = r.stance in ("long", "short")
    said = _chip(r.stance)
    if side and np.isfinite(r.pressure):
        said += f" · {r.pressure:.0%} {r.press_word}"
    if r.stance == "no data":
        held10 = "— (no reading that day)"
    elif r.held10 is None:
        held10 = f"not known yet ({r.after} of 10 sessions)"
    elif r.held10 and np.isfinite(r.flip_n) and r.flip_n <= fs.PRESS_H:
        held10 = (f"🟡 same label on {r.date10:%d %b}, but it changed in between "
                  f"({str(r.flip_to).upper()} on {r.flip_date:%d %b})")
    elif r.held10:
        held10 = f"✅ yes — still {r.stance.upper()} on {r.date10:%d %b}"
    else:
        held10 = f"❌ no — {str(r.flip_to).upper()} on {r.flip_date:%d %b}"
    if r.stance == "no data":
        lasted = "—"
    elif not np.isfinite(r.flip_n):
        lasted = f"still {r.stance.upper()} on {r.end_date:%d %b} ({r.after}+ sessions)"
    elif r.flip_n == 1:
        lasted = f"changed the next session → {str(r.flip_to).upper()} on {r.flip_date:%d %b}"
    else:
        lasted = f"{int(r.flip_n) - 1} more sessions → {str(r.flip_to).upper()} on {r.flip_date:%d %b}"
    exit_ = r.flip_date if pd.notna(r.flip_date) else r.end_date
    if side:
        trade = (f"{_pct(r.hold_sig)} · {'made money' if r.hold_sig > 5e-4 else 'lost money' if r.hold_sig < -5e-4 else 'about flat'}"
                 f" ({d0:%d %b} → {exit_:%d %b})")
        bw = f"best {_pct(r.best)} · worst {_pct(r.worst)}"
    elif r.stance == "flat":
        trade = f"no side · price {_pct(r.hold_ret)} while FLAT"
        bw = "—"
    else:
        trade, bw = "—", "—"
    return {"Month": month, "Said then": said, "Still the same 10 sessions later?": held10,
            "How long the label lasted": lasted, "Trading the label": trade, "Best · worst on the way": bw,
            "Price 10 sessions later": _pct(r.r10) if np.isfinite(r.r10) else f"— ({r.after} sessions so far)",
            "By the latest date": f"{_pct(r.r_end)} · now {_chip(r.st_end)}"}


def _bt_story(r, d0, day) -> str:
    """The ALL MONTHS row in one plain paragraph."""
    if r.stance == "no data":
        return f"On {d0:%d %b} the table had no reading for the whole book."
    said = f"On **{d0:%d %b}** the table said **{r.stance.upper()}**"
    if r.stance in ("long", "short") and np.isfinite(r.pressure):
        said += f" with **{r.pressure:.0%} pressure ({r.press_word})**"
    if np.isfinite(r.flip_n):
        what = (f"It changed the very next session, to {str(r.flip_to).upper()} on {r.flip_date:%d %b}" if r.flip_n == 1
                else f"It stayed {r.stance.upper()} for {int(r.flip_n) - 1} more sessions and turned "
                     f"{str(r.flip_to).upper()} on {r.flip_date:%d %b}")
    else:
        what = f"It is still {r.stance.upper()} on {r.end_date:%d %b}, {r.after} sessions later"
    exit_ = r.flip_date if pd.notna(r.flip_date) else r.end_date
    if r.stance in ("long", "short"):
        trade = (f"Trading it from the {d0:%d %b} close to the {exit_:%d %b} close: **{_pct(r.hold_sig)}** "
                 f"(best {_pct(r.best)}, worst {_pct(r.worst)} along the way)")
    else:
        trade = f"While FLAT the price moved {_pct(r.hold_ret)}"
    return (f"{said}. {what}. {trade}. From {d0:%d %b} to {day:%d %b} the price moved {_pct(r.r_end)}; "
            f"the table now reads {_chip(r.st_end)}.")


def _lean_cells(r: dict, b: dict, t: pd.DataFrame) -> dict:
    """Second row: the last 5 sessions of the whole book, and what followed the same pattern before.
    Description plus base rates — the 5-session pattern did not call the next 1-2 sessions on NSE."""
    lot = b.get("lot")
    q5 = r.get("q5", "—")
    if q5 == "—":
        chip = "—"
    elif q5 == "quiet":
        chip = "■ no clear side"
    else:
        chip = ("▲ up" if fs.LEAN_SIDE[q5] > 0 else "▼ down") + f" · {fs.LEAN_KIND[q5]}"
    trend = str(t.loc[t["slot"] == "all", "stance"].iloc[0]) if (t["slot"] == "all").any() else "no data"
    rel = {"with": f"with the {trend.upper()} trend", "against": f"AGAINST the {trend.upper()} trend",
           "no trend": "trend is FLAT / not read", "no side": "no side to compare"}.get(r.get("rel"), "—")
    runn, since = r.get("runn"), r.get("run_from")
    if q5 in fs.LEAN_SIDE and runn and pd.notna(since):
        rel = f"{int(runn)} session{'s' if runn != 1 else ''} · since {pd.Timestamp(since):%d %b} · {rel}"
    pr = r.get("press", np.nan)
    keep = (f"{pr * 100:.0f}% still {'up' if fs.LEAN_SIDE.get(q5, 0) > 0 else 'down'} in 2 sessions · "
            f"{fs.press_word(pr)}" if q5 in fs.LEAN_SIDE and pr is not None and np.isfinite(pr) else None)
    up, n = r.get("up", np.nan), int(r.get("n", 0) or 0)
    base = r.get("up_all", np.nan)
    if q5 in ("—",):
        odds = "—"
    elif n < 30 or not np.isfinite(up):
        odds = f"too few past cases ({n})"
    else:
        tt, days = r.get("t", np.nan), int(r.get("days", 0) or 0)
        verdict = ("stands out" if np.isfinite(tt) and abs(tt) >= fs.LEAN_T else "no real difference")
        odds = (f"price: next 2 days rose {up * 100:.0f} in 100" + (f" vs {base * 100:.0f} any day" if np.isfinite(base) else "")
                + f" · {verdict} ({days:,} days)")
    if keep:
        odds = keep + " · " + odds
    r5 = r.get("r5", np.nan)
    tv = r.get("turn5", np.nan)
    oi5 = r.get("oi5", np.nan)
    d5 = r.get("d5_raw", np.nan)
    if q5 == "—" and np.isfinite(r5):
        says = "OI: too new to know its usual path (needs 4 past expiry cycles)"
    else:
        says = None
    says = says or "—" if q5 == "—" else (f"{q5} · OI {np.expm1(oi5) * 100:+.0f}% vs its usual path" if q5 != "quiet" else
                                  f"quiet · OI {np.expm1(oi5) * 100:+.0f}% vs its usual path")
    oiday = (f"{d5 / lot:+,.0f} contracts in 5 sessions" if lot and np.isfinite(d5) else
             f"{d5:+,.0f} shares in 5 sessions" if np.isfinite(d5) else "—")
    return {"Month": "next 1–2 days · read on the last 5 sessions",
            "Traded value ₹ Cr/day": f"₹{tv:,.0f} Cr (5-day avg)" if np.isfinite(tv) else "—",
            "Trend stance": chip, "Stance held for": rel,
            "Pressure behind it": odds,
            "Since the flip": f"price {r5 * 100:+.1f}% in 5 sessions" if np.isfinite(r5) else "—",
            "What changed today": ("expiry inside: part of the OI change is the roll" if r.get("settle5") else "—"),
            "What OI says": says, "OI vs previous session": oiday}


def _oi_lead(v) -> str:
    return str(v).split(" · ")[0].strip()


def _price_strip(b: dict, h: pd.DataFrame, x) -> None:
    d = h[["blk", "spot", "prev", "high", "low"]].copy()
    d["pts"], d["pct"] = d["spot"] - d["prev"], (d["spot"] / d["prev"] - 1) * 100
    e = d.dropna(subset=["pts"])
    if e.empty:
        return
    st.markdown(f"**{_name(b['symbol']).upper()}** — bars: {'points' if b['inst'] == 'FUTIDX' else '₹'} gained or lost "
                "that session, :yellow[●] line: close")
    e = e.assign(lbl=[_n(v, "+,.0f" if abs(v) >= 10 else "+,.1f") for v in e["pts"]])
    lim = max(float(e["pts"].abs().max()), 1e-6) * 1.3
    ax = x.axis(None)
    tip = [alt.Tooltip("blk:N", title="session"), alt.Tooltip("pts:Q", title="move", format="+,.2f"),
           alt.Tooltip("pct:Q", title="move %", format="+.2f"), alt.Tooltip("spot:Q", title="close", format=",.2f"),
           alt.Tooltip("high:Q", format=",.2f"), alt.Tooltip("low:Q", format=",.2f")]
    y = alt.Y("pts:Q", title=None, scale=alt.Scale(domain=[-lim, lim]),
              axis=alt.Axis(format="+,.0f", minExtent=_Y_W, maxExtent=_Y_W, tickCount=5))
    layers = [alt.Chart(e).mark_bar(opacity=0.85).encode(
        x=ax, y=y, tooltip=tip, color=alt.condition("datum.pts >= 0", alt.value(_UP), alt.value(_DN)))]
    if len(h) <= 24:
        t = dict(fontSize=10, fontWeight="bold", color="#e6e6e6")
        layers += [alt.Chart(e[e["pts"] >= 0]).mark_text(baseline="bottom", dy=-3, **t).encode(x=ax, y=y, text="lbl:N"),
                   alt.Chart(e[e["pts"] < 0]).mark_text(baseline="top", dy=3, **t).encode(x=ax, y=y, text="lbl:N")]
    chart = alt.layer(*layers)
    if len(e) > 1:
        lo, hi = float(e["spot"].min()), float(e["spot"].max())
        pad = max(hi - lo, 1e-6) * 0.35
        yu = alt.Y("spot:Q", axis=None, scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False, nice=False))
        chart = alt.layer(chart, alt.layer(
            alt.Chart(e).mark_line(color="#ffffff", strokeWidth=1.5, opacity=0.8).encode(x=ax, y=yu),
            alt.Chart(e).mark_point(filled=True, size=40, color="#ffd54f", opacity=1).encode(x=ax, y=yu, tooltip=tip),
        )).resolve_scale(y="independent")
    st.altair_chart(chart.properties(height=190), width="stretch")


def _grid(b: dict, h: pd.DataFrame, days: list, blk: dict, x) -> None:
    a = h[["trade_date", "state", "lean", "d_px", "d_oi", "oi", "vol"]].assign(row="ALL MONTHS", contract="all")
    m = fb.month_states(b["months"], list(h["trade_date"]), n=4)
    rows = ["ALL MONTHS"]
    if len(m):                             # near = the nearest month alive after that close, as in the stance table
        m = m[m["expiry"] > m["trade_date"]]
        m = m.assign(rank=m.groupby("trade_date").cumcount())
        m = m[m["rank"] < 3]
    if len(m):
        m = m[(m["oi"] > 0) | (m["vol"] > 0)]
        if "oi_c" in m:                    # one month's own figures in its OWN lot (revised-lot series)
            m = m.assign(oi=m["oi_c"], d_oi=m["d_oi_c"])
        m = m.assign(row=m["rank"].map({0: "near", 1: "next", 2: "far"}),
                     contract=[f"{e:%d %b %Y}" for e in m["expiry"]])
        rows += ["near", "next", "far"]
        a = pd.concat([a, m[list(a.columns)]], ignore_index=True)
    a["blk"], a["effect"] = a["trade_date"].map(blk), _eff(a["lean"])
    a["cell"] = a["state"].map(_WORD if len(days) <= 11 else _CODE)
    base = alt.Chart(a[["blk", "row", "effect", "cell", "contract", "state", "d_px", "d_oi", "oi", "vol"]]).encode(
        x=x, y=alt.Y("row:N", sort=rows, title=None, scale=alt.Scale(domain=rows), axis=alt.Axis(
            labelFontSize=11, labelFontWeight="bold", minExtent=_Y_W, maxExtent=_Y_W)))
    tip = [alt.Tooltip("blk:N", title="session"), alt.Tooltip("contract:N"), alt.Tooltip("state:N", title="who"),
           alt.Tooltip("d_px:Q", title="price change", format="+,.2f"),
           alt.Tooltip("d_oi:Q", title="OI change (contracts)", format="+,.0f"),
           alt.Tooltip("oi:Q", title="OI", format=",.0f"), alt.Tooltip("vol:Q", title="volume", format=",.0f")]
    st.altair_chart((base.mark_rect(stroke="#0e1117").encode(color=_colour(), tooltip=tip)
                     + base.mark_text(fontSize=11 if len(days) <= 11 else 10, fontWeight="bold", color="#fff")
                     .encode(text="cell:N")).properties(height=40 * len(rows) + 26), width="stretch")


def _oi_bars(h: pd.DataFrame, x) -> bool:
    d = h.dropna(subset=["d_oi"])
    if d.empty:
        return False
    st.markdown("**Contracts added or cut per session, all months** — coloured by who was keener")
    d = d.assign(who=d["state"].where(d["state"].isin(_FOUR), "quiet / unclear"))
    st.altair_chart(alt.Chart(d[["blk", "d_oi", "who", "d_oi_pct", "is_expiry"]]).mark_bar().encode(
        x=x, y=alt.Y("d_oi:Q", title=None, axis=alt.Axis(format="~s", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("who:N", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
            domain=[*_FOUR, "quiet / unclear"], range=[*_FOUR_COL, "#8a93a3"])),
        tooltip=[alt.Tooltip("blk:N", title="session"), "who:N",
                 alt.Tooltip("d_oi:Q", title="OI change", format="+,.0f"),
                 alt.Tooltip("d_oi_pct:Q", title="%", format="+.1f"),
                 alt.Tooltip("is_expiry:N", title="expiry day")]).properties(height=230), width="stretch")
    return True


def _oi_level(b: dict, days: list, blk: dict, x) -> bool:
    m = b["months"]
    m = m[m["trade_date"].isin(days) & (m["oi"] > 0)].copy()
    if m.empty:
        return False
    st.markdown("**Open contracts by month** — the roll is one colour handing over to the next")
    m["blk"], m["contract"] = m["trade_date"].map(blk), [f"{e:%d %b %Y}" for e in m["expiry"]]
    m["ord"] = m["expiry"].astype("int64")
    names = [f"{e:%d %b %Y}" for e in sorted(m["expiry"].unique())]
    pal = ["#2196F3", "#FF9800", "#9C27B0", "#26a69a", "#e91e63", "#9aa4b2", "#8bc34a", "#795548"]
    if "oi_c" not in m:
        m["oi_c"] = m["oi"]
    # stacked in ONE unit (shares ÷ the near month's lot) so the roll hands over cleanly; the hover
    # gives the month's own contracts too (they differ for a revised-lot series)
    st.altair_chart(alt.Chart(m[["blk", "contract", "oi", "d_oi", "ord", "oi_c"]]).mark_bar().encode(
        x=x, y=alt.Y("oi:Q", title=None, axis=alt.Axis(format="~s", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("contract:N", title=None, sort=names, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
            domain=names, range=[pal[i % len(pal)] for i in range(len(names))])), order=alt.Order("ord:Q"),
        tooltip=[alt.Tooltip("blk:N", title="session"), "contract:N",
                 alt.Tooltip("oi:Q", title="OI (near month's lot)", format=",.0f"),
                 alt.Tooltip("oi_c:Q", title="OI (this month's own contracts)", format=",.0f"),
                 alt.Tooltip("d_oi:Q", title="change (near month's lot)", format="+,.0f")]).properties(height=240),
        width="stretch")
    return True


# ── price action, contract by contract (EOD twin of eqbtst's Index F&O futures panels) ─────────
_PA_STYLES = ("Candles", "Line")
_PA_MODES = ("All months (roll-free)", "Each contract")
_PA_UP, _PA_DN, _PA_FLAT = "#22b864", "#e04848", "#8a93a3"
_PA_COL = {**dict(zip(_FOUR, _FOUR_COL)), "Roll": "#5c6470", "Quiet": "#8a93a3", "Unclear": "#8a93a3"}
_PA_DOJI = 0.004          # a body thinner than this share of the panel's range is drawn this thick
_PA_WILD = 3.0            # a thin session's wick past its body by more than this × the usual range: off scale
_PA_AX = dict(labelFontSize=11, labelColor="#9aa4b2", gridOpacity=0.12)


_PA_PAD = 0.3            # gap between candles, a share of a session's step (the hover band fills it)


def _pa_room(n: int) -> list:
    """Blank sessions after the last one: room for the latest close's tag right of its candle (eqbtst
    leaves 9% of the clock free; a tag spilling over the edge makes Vega shrink that panel alone)."""
    return ["\u2007" * (i + 1) for i in range(2 if n <= 25 else 3 if n <= 45 else 4)]


def _pa_x(order: list):
    dom = list(order) + _pa_room(len(order))
    return alt.X("blk:O", title=None, sort=dom, scale=alt.Scale(domain=dom, paddingInner=_PA_PAD, paddingOuter=0.2),
                 axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap="greedy", labelSeparation=8,
                               labelColor="#9aa4b2"))


def _pa_cross(x, y_field: str, ysc, yax, data: pd.DataFrame, tip: list, fmt: str) -> list:
    """eqbtst's crosshair (Index F&O futures): every session owns a transparent FULL-HEIGHT band laid on
    top, so the pointer anywhere in its column picks it (no dead zone between candles, no voronoi);
    dashed rules through it and its session + value read out in the panel's top-right corner (beside the
    pointer the text ran off the right edge). The rules and the read-out are drawn BEFORE the band: under
    the pointer they would steal it (pointerout -> flicker). Every layer keeps the panel's axis."""
    sel = alt.selection_point(on="pointerover", fields=["blk"], empty=False, clear="pointerout")
    y = alt.Y(f"{y_field}:Q", title=None, scale=ysc, axis=yax)       # axis=None here would erase the panel's axis
    lo, hi = (float(v) for v in ysc.domain)
    rs = dict(color="#cfd5df", strokeDash=[3, 3], strokeWidth=1, opacity=0.9)
    read = (alt.Chart(data).transform_filter(sel).transform_calculate(
                xl=f"datum.blk + '   ' + format(datum['{y_field}'], '{fmt}')")
            .mark_text(align="right", baseline="top", dx=-6, dy=6, fontSize=12, fontWeight="bold", color="#ffffff")
            .encode(x=alt.value("width"), y=alt.value(0), text="xl:N"))
    band = (alt.Chart(data).transform_calculate(ylo=f"{lo}", yhi=f"{hi}")
            .mark_bar(opacity=0.001, width={"band": 1 / (1 - _PA_PAD)})
            .encode(x=x, y=alt.Y("ylo:Q", title=None, scale=ysc, axis=yax), y2="yhi:Q", tooltip=tip)
            .add_params(sel))
    return [alt.Chart(data).mark_rule(**rs).encode(x=x).transform_filter(sel),
            alt.Chart(data).mark_rule(**rs).encode(y=y).transform_filter(sel),
            read, band]


def _pa_align(pos: int, n: int) -> str:
    """Text anchored at the panel's edge sessions grows inward, never off the chart."""
    # the last session has the blank room _pa_x keeps on its right: centred text fits there
    return "left" if n > 4 and pos <= 0 else "center"


def _pa_oi(g: pd.DataFrame, x, candles: bool, unit: str, order: list, level: bool = False):
    """level=False: one contract's open contracts. level=True: all months, change since the
    window began (oi / oi0 hold the level), with a zero line, settlement steps and every
    session's word on its candle."""
    k = (g[g["oi"].notna()] if level else g[g["oi"].notna() & ((g["oi"] > 0) | (g["oi0"] > 0))]).copy()
    if k.empty:
        return None
    k["c"] = k["state"].map(_PA_COL).fillna(_PA_FLAT)
    k["who"] = [f"{_dot(fb.lean_of(w))} {t}" for w, t in zip(
        k["state"], k["state"].map(_WORD).replace({"·": "quiet (under 0.5%)", "?": "unclear", "roll": "roll / expiry"}))]
    k["has"] = k["d_oi"].notna()
    lo = float(np.nanmin([k["oi"].min(), k["oi0"].min()]))
    hi = float(np.nanmax([k["oi"].max(), k["oi0"].max()]))
    if level:
        k["was"] = k["oi0"] - k["gap"].fillna(0.0)              # where the previous session closed
        lo, hi = min(lo, 0.0, float(k["was"].min())), max(hi, 0.0, float(k["was"].max()))
    pad = max(hi - lo, abs(hi) * 0.02, 1.0) * 0.2
    ysc = alt.Scale(domain=[lo - pad if level else max(0.0, lo - pad), hi + pad], nice=False, zero=False)
    yax = alt.Axis(format="~s", tickCount=5, minExtent=_Y_W, maxExtent=_Y_W, **_PA_AX)
    story = _pa_tip(g)
    if story:                # the Index F&O futures tooltip, compact (eqbtst fut_tip)
        tip = [alt.Tooltip("span:N", title="session"), *story]
    else:
        tip = None
    tip = tip or [alt.Tooltip("blk:N", title="session"),
           *([] if story else [alt.Tooltip("who:N", title="who (grid, ALL MONTHS)" if level else "who (grid)")]),
           *([alt.Tooltip("oi:Q", title=f"since the window began, {unit}", format="+,.0f"),
              alt.Tooltip("tot:Q", title=f"all months OI, {unit}", format=",.0f")] if level else
             [alt.Tooltip("oi0:Q", title=f"OI open (previous session), {unit}", format=",.0f"),
              alt.Tooltip("oi:Q", title=f"OI close, {unit}", format=",.0f")]),
           alt.Tooltip("d_oi:Q", title="OI change", format="+,.0f"),
           *(story or [alt.Tooltip("move:Q", title="price change %", format="+.2f")]),
           alt.Tooltip("vol:Q", title="contracts traded", format=",.0f")]
    col = alt.Color("c:N", scale=None, legend=None)
    y = alt.Y("oi:Q", title=None, scale=ysc, axis=yax)
    if candles:
        rng = float(ysc.domain[1] - ysc.domain[0])
        eps = rng * _PA_DOJI / 2
        a, b_ = np.fmin(k["oi0"], k["oi"]), np.fmax(k["oi0"], k["oi"])
        thin = (b_ - a) < 2 * eps
        k["b_lo"] = np.where(thin, (a + b_) / 2 - eps, a)
        k["b_hi"] = np.where(thin, (a + b_) / 2 + eps, b_)
        yb = alt.Y("b_lo:Q", title=None, scale=ysc, axis=yax)
        body = k[k["has"]]
        layers = [alt.Chart(body[body["up"]]).mark_bar(strokeWidth=1).encode(
                      x=x, y=yb, y2="b_hi:Q", color=col, stroke=col, tooltip=tip),
                  alt.Chart(body[~body["up"]]).mark_bar(fill="#0e1117", strokeWidth=1.6).encode(
                      x=x, y=yb, y2="b_hi:Q", stroke=col, tooltip=tip)]
        first = k[~k["has"]]                 # listed today / ex-date: a level, no change to draw
        if len(first):
            layers.append(alt.Chart(first).mark_tick(thickness=2, color=_PA_FLAT).encode(x=x, y=y, tooltip=tip))
    else:
        # all months: the line breaks at a settlement step (drawn dashed below), so the expired month's
        # positions leaving at the bell never read as a session's selling
        k["seg"] = ((k["gap"].abs() > np.maximum(1.0, 0.002 * k["tot"])).cumsum() if level else 0)
        # each session's piece in its word's colour (eqbtst's OI line), from where its trading started to
        # its close; a settlement step is drawn apart (dashed, below), so no piece crosses it
        k["pblk"] = k["blk"].shift()
        pc = k[k["has"] & k["pblk"].notna() & (k["seg"].eq(k["seg"].shift()) if level else True)]
        layers = [alt.Chart(k).mark_line(color="#4a505a", strokeWidth=1.2).encode(x=x, y=y, detail="seg:N"),
                  alt.Chart(pc).mark_rule(strokeWidth=3, strokeCap="round").encode(
                      x=alt.X("pblk:O", title=None, sort=order, scale=x["scale"], axis=x["axis"]), x2="blk:O",
                      y=alt.Y("oi0:Q", title=None, scale=ysc, axis=yax), y2="oi:Q", color=col),
                  alt.Chart(k).mark_point(filled=True, size=70, stroke="#0e1117", strokeWidth=1).encode(
                      x=x, y=y, color=col, tooltip=tip)]
    if level:
        layers.insert(0, alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color="#555", strokeDash=[3, 3])
                      .encode(y=alt.Y("z:Q", scale=ysc, axis=yax)))
        # a month that settled at expiry leaves the next file without a session's trading: a dashed
        # grey step from the previous close to this candle's open, named — never drawn as unwinding
        st_ = k[k["gap"].abs() > np.maximum(1.0, 0.002 * k["tot"])].copy()
        if len(st_):
            st_["sl"] = [f"settled {v:+,.0f}" if v < 0 else f"listed {v:+,.0f}" for v in st_["gap"]]
            layers += [alt.Chart(st_).mark_rule(color="#8a93a3", strokeDash=[4, 3], strokeWidth=2).encode(
                           x=x, y=alt.Y("was:Q", title=None, scale=ysc, axis=yax), y2="oi0:Q",
                           tooltip=[alt.Tooltip("blk:N", title="session"),
                                    alt.Tooltip("gap:Q", title="left at expiry settlement (no trade)", format="+,.0f")]),
                       alt.Chart(st_).mark_text(align="right", dx=-9, fontSize=10, color="#9aa4b2").encode(
                           x=x, y=alt.Y("oi0:Q", scale=ysc, axis=yax), text="sl:N")]
    # the three biggest named moves of the window, eqbtst-style 'LB +805'
    lab = k[k["state"].isin(_FOUR) & k["has"]].assign(a=lambda d: d["d_oi"].abs()).nlargest(3, "a")
    if level and len(order) <= 25:
        # every other session's word in small type, so the sequence reads candle by candle
        rest = k[k["has"] & ~k.index.isin(lab.index)].copy()
        rest["code"] = rest["state"].map(_CODE)
        t2 = dict(fontSize=10, color="#c2c8d0")
        layers += [alt.Chart(rest[rest["up"]]).mark_text(dy=-9, **t2).encode(x=x, y=y, text="code:N"),
                   alt.Chart(rest[~rest["up"]]).mark_text(dy=11, **t2).encode(x=x, y=y, text="code:N")]
    if len(lab):
        lab = lab.assign(lab=[f"{_CODE[s]} {v:+,.0f}" for s, v in zip(lab["state"], lab["d_oi"])],
                         pos=[order.index(b_) for b_ in lab["blk"]]).sort_values("pos")
        # two labels on neighbouring sessions, same side, overprint: lift the second one row
        lift, prev = [], None
        for p_, u in zip(lab["pos"], lab["up"]):
            lift.append(bool(prev and p_ - prev[0] <= 1 and u == prev[1] and not prev[2]))
            prev = (p_, u, lift[-1])
        lab["dy"] = [(-13 if u else 15) + (-14 if u else 14) * lf for u, lf in zip(lab["up"], lift)]
        lab["al"] = [_pa_align(p_, len(order)) for p_ in lab["pos"]]
        t = dict(fontSize=11, fontWeight="bold", color="#f2f4f7")
        layers.append(alt.Chart(lab).mark_circle(size=55, color="#f2f4f7", stroke="#0e1117", strokeWidth=1.5)
                      .encode(x=x, y=y))
        for (dy, al), sub in lab.groupby(["dy", "al"]):
            layers.append(alt.Chart(sub).mark_text(dy=int(dy), align=al, **t).encode(x=x, y=y, text="lab:N"))
    layers += _pa_cross(x, "oi", ysc, yax, k, tip, ",.0f")
    return alt.layer(*layers).properties(height=230)


def _pa_price(g: pd.DataFrame, x, candles: bool, thin_vol: float, order: list):
    k = g[g["px"].notna()].copy()
    if k.empty:
        return None, []
    notes = []
    real = k["ohlc_ok"].astype(bool)
    k["o"] = k["open"].where(real, k["px"])
    k["h"] = k["high"].where(real, k["px"])
    k["l"] = k["low"].where(real, k["px"])
    body_lo, body_hi = np.fmin(k["o"], k["px"]), np.fmax(k["o"], k["px"])
    span = (k["h"] - k["l"]).where(real)
    usual = float(span.median()) if span.notna().any() else 0.0
    # a stray print in a thin month can stretch one wick across the panel and flatten the rest:
    # keep it out of the scale (drawn clipped, its real value in the tooltip)
    wild = real & (k["vol"] < thin_vol) & (((k["h"] - body_hi) > _PA_WILD * usual)
                                         | ((body_lo - k["l"]) > _PA_WILD * usual)) & (usual > 0)
    lo = float(np.fmin(k["l"].where(~wild, body_lo - usual), k["px"]).min())
    hi = float(np.fmax(k["h"].where(~wild, body_hi + usual), k["px"]).max())
    rng = max(hi - lo, hi * 0.001)
    d_lo, d_hi = lo - rng * 0.12, hi + rng * 0.2
    # the close before the window (eqbtst: yesterday's close, dashed) — the first candle's gap is read
    # against it; drawn only when it sits near the range, so a far one never flattens the candles
    f0 = k.iloc[0]
    prev_px = float(f0["px"] - f0["d_px"]) if pd.notna(f0["d_px"]) else np.nan
    show_prev = bool(np.isfinite(prev_px) and d_lo - rng * 0.5 <= prev_px <= d_hi + rng * 0.5)
    if show_prev:
        d_lo, d_hi = min(d_lo, prev_px - rng * 0.05), max(d_hi, prev_px + rng * 0.05)
    ysc = alt.Scale(domain=[d_lo, d_hi], nice=False, zero=False)
    yax = alt.Axis(format=",.0f", tickCount=6, minExtent=_Y_W, maxExtent=_Y_W, **_PA_AX)
    k["dir"] = np.where(k["px"] > k["o"], "up", np.where(k["px"] < k["o"], "down", "flat"))
    k["pc"] = k["dir"].map({"up": _PA_UP, "down": _PA_DN, "flat": _PA_FLAT})
    eps = rng * _PA_DOJI / 2
    thin = (body_hi - body_lo) < 2 * eps
    k["b_lo"] = np.where(thin, (body_lo + body_hi) / 2 - eps, body_lo)
    k["b_hi"] = np.where(thin, (body_lo + body_hi) / 2 + eps, body_hi)
    k["gap"] = 100 * (k["o"] / (k["px"] - k["d_px"]) - 1)
    k["t_ohlc"] = [" · ".join("—" if pd.isna(v) else f"{v:,.2f}" for v in (a, b_, c, d_))
                   for a, b_, c, d_ in zip(k["open"].where(real), k["high"].where(real), k["low"].where(real), k["px"])]
    story = _pa_tip(g)
    tip = ([alt.Tooltip("span:N", title="session"),
            alt.Tooltip("t_ohlc:N", title="open · high · low · close"),
            alt.Tooltip("gap:Q", title="open vs previous close %", format="+.2f"), *story] if story else None)
    tip = tip or [alt.Tooltip("blk:N", title="session"),
           alt.Tooltip("open:Q", title="open", format=",.2f"), alt.Tooltip("high:Q", title="high", format=",.2f"),
           alt.Tooltip("low:Q", title="low", format=",.2f"), alt.Tooltip("px:Q", title="close", format=",.2f"),
           *(_pa_tip(g) or [alt.Tooltip("move:Q", title="close vs previous close %", format="+.2f")]),
           alt.Tooltip("gap:Q", title="open vs previous close %", format="+.2f"),
           alt.Tooltip("vol:Q", title="contracts traded", format=",.0f")]
    y = alt.Y("px:Q", title=None, scale=ysc, axis=yax)
    col = alt.Color("pc:N", scale=None, legend=None)
    if candles:
        c = k[real]
        layers = [alt.Chart(c).mark_rule(strokeWidth=1.5, clip=True).encode(
                      x=x, y=alt.Y("l:Q", title=None, scale=ysc, axis=yax), y2="h:Q", color=col, tooltip=tip),
                  alt.Chart(c).mark_bar(clip=True).encode(
                      x=x, y=alt.Y("b_lo:Q", title=None, scale=ysc, axis=yax), y2="b_hi:Q", color=col, tooltip=tip)]
        bare = k[~real]
        if len(bare):                       # traded, but the file's open / high / low are unusable
            layers.append(alt.Chart(bare).mark_tick(thickness=2, color=_PA_FLAT).encode(x=x, y=y, tooltip=tip))
            notes.append(f"{len(bare)} session(s) with no usable open / high / low in the file: close only (grey tick).")
    else:
        k["mc"] = np.where(k["move"] > 0, _PA_UP, np.where(k["move"] < 0, _PA_DN, _PA_FLAT))
        layers = [alt.Chart(k).mark_rule(color="#3a4250", strokeWidth=3, clip=True).encode(
                      x=x, y=alt.Y("l:Q", title=None, scale=ysc, axis=yax), y2="h:Q"),
                  alt.Chart(k).mark_line(color="#e6e6e6", strokeWidth=1.5).encode(x=x, y=y),
                  alt.Chart(k).mark_point(filled=True, size=55).encode(
                      x=x, y=y, color=alt.Color("mc:N", scale=None, legend=None), tooltip=tip)]
    if "switch" in k and k["switch"].any():
        sw = k[k["switch"]].assign(sl=lambda d: [f"→ {e:%d %b}" for e in d["expiry"]])
        layers.insert(0, alt.Chart(sw).mark_rule(color="#6b7280", strokeDash=[2, 4], strokeWidth=1.5).encode(x=x))
        layers.append(alt.Chart(sw).mark_text(align="left", dx=4, fontSize=10, color="#9aa4b2", baseline="top").encode(
            x=x, y=alt.value(4), text="sl:N"))
        notes.append("Dotted line = the price moves to the next contract (the near one expired): the step across it "
                     "is partly the carry between two months, not a move.")
    if wild.any():
        notes.append("Off scale (a thin session's stray print): " + ", ".join(
            f"{r.blk} {r.l:,.0f}–{r.h:,.0f}" for r in k[wild].itertuples()) + ".")
    ih, il = k["h"].idxmax(), k["l"].idxmin()
    tags = []
    if not wild.get(ih, False):
        tags.append(dict(blk=k.at[ih, "blk"], v=k.at[ih, "h"], tag=f"high {k.at[ih, 'h']:,.0f}", dy=-10))
    if not wild.get(il, False):
        tags.append(dict(blk=k.at[il, "blk"], v=k.at[il, "l"], tag=f"low {k.at[il, 'l']:,.0f}", dy=12))
    # the latest close (eqbtst's right-hand tag), above its candle, unless the high / low tag sits on or
    # next to it (they would overprint)
    il_ = k.index[-1]
    pl = order.index(k.at[il_, "blk"])
    last_tag = None
    if pl == len(order) - 1:
        last_tag = pd.DataFrame([dict(blk=k.at[il_, "blk"], v=float(k.at[il_, "px"]), tag=f"{k.at[il_, 'px']:,.0f}")])
    if show_prev:
        pv = pd.DataFrame([dict(blk=k["blk"].iloc[0], v=prev_px, tag=f"prev close {prev_px:,.0f}")])
        layers.insert(0, alt.Chart(pv).mark_rule(color="#8a93a3", strokeDash=[3, 3])
                      .encode(y=alt.Y("v:Q", scale=ysc, axis=yax)))
        for i_, halo in enumerate((dict(stroke="#0e1117", strokeWidth=3, strokeJoin="round"), {})):
            layers.insert(1 + i_, alt.Chart(pv).mark_text(align="left", dx=-4, dy=-7, fontSize=10, color="#9aa4b2",
                                                          **halo)
                          .encode(x=x, y=alt.Y("v:Q", scale=ysc, axis=yax), text="tag:N"))
    if last_tag is not None:              # right of the last candle, in the room _pa_x keeps free
        layers.append(alt.Chart(last_tag).mark_text(align="left", dx=9, fontSize=11, fontWeight="bold",
                                                     color="#ffd54f")
                      .encode(x=x, y=alt.Y("v:Q", scale=ysc, axis=yax), text="tag:N"))
    for t_ in tags:
        al = _pa_align(order.index(t_["blk"]), len(order))
        layers.append(alt.Chart(pd.DataFrame([t_])).mark_text(dy=t_["dy"], align=al, fontSize=12, fontWeight="bold",
                                                              color="#ffd54f")
                      .encode(x=x, y=alt.Y("v:Q", scale=ysc, axis=yax), text="tag:N"))
    layers += _pa_cross(x, "px", ysc, yax, k, tip, ",.1f")
    return alt.layer(*layers).properties(height=270), notes


def _n_s(n) -> str:
    return f"{n} session{'' if n == 1 else 's'}"


def _pa_word(w: str) -> str:
    return (f"{_dot(fb.lean_of(w))} " + (_WORD[w] if w in _FOUR else "positions hardly moved" if w == "Quiet" else
                                         "expiry / roll, no word" if w == "Roll" else "side unclear"))


def _pa_story(g: pd.DataFrame, b: dict, oi_s: pd.Series, lvl: pd.Series, px_of, unit: str, px_unit: str,
              grid_word: bool = True, roll: pd.Series | None = None) -> pd.DataFrame:
    """The hover as ONE story on ONE basis, in time order, two back-to-back stretches:
         ① before it — from the cycle's start up to the session before
         ② this session
    each read by the grid's rule (price × OI, state_of: quiet under 0.5% / 10 contracts, unclear under a
    0.05% move). Nothing is judged against 'usual growth' here (that turned 'OI up, price up' into
    'covering' and contradicted the session's own word — user, 7 Dec 2026).
      oi_s  — OI change per session that counts (all months: expiry days 0; a contract: its own)
      lvl   — OI level per session (for the % and the quiet floor)
      px_of — f(contract expiry) -> that contract's closes by session; ①② on the session's own
              contract (never across a roll)
    Series cover the board's whole history, so a stretch can start before the window."""
    g = g.copy()
    cal = sorted(set(b["hist"]["trade_date"]))
    pos = {d: i for i, d in enumerate(cal)}
    exp_days = sorted(b["hist"].loc[b["hist"]["is_expiry"].astype(bool), "trade_date"])
    last = cal[-1]
    u, cur = (" pts", "") if px_unit == "pts" else ("", "₹")
    roll_days = set(roll.index[roll]) if roll is not None else set()

    def sgn(v):
        return "+" if v >= 0 else "−"

    def seg(a, z, c):
        """(a, z]: a = the close it starts from, z = the close it ends at, price on contract c."""
        p = px_of(c)
        pa, pz = p.get(a), p.get(z)
        chg = float(oi_s[(oi_s.index > a) & (oi_s.index <= z)].sum())
        lz = lvl.get(z, np.nan)
        n = pos[z] - pos[a] if a in pos and z in pos else None
        if pa is None or pz is None or pd.isna(pa) or pd.isna(pz) or pa <= 0:
            return None
        dp = pz - pa
        w = fb.state_of(dp, chg, pz, lz) if pd.notna(lz) else "Unclear"
        base = lz - chg if pd.notna(lz) else np.nan
        oi = f"OI {sgn(chg)}{abs(chg):,.0f} {unit}" + (f" ({sgn(chg)}{abs(100 * chg / base):.1f}%)" if base > 0 else "")
        txt = (f"price {sgn(dp)}{cur}{abs(dp):,.1f}{u} ({sgn(dp)}{abs(100 * dp / pa):.2f}%) · {oi}")
        if roll_days and any(a < d <= z for d in roll_days):
            txt += " · roll inside: part of it is positions moving between months"
        return w, txt, n

    before, this = [], []
    for d, c, gw in zip(g["trade_date"], g["expiry"], g["state"]):
        i = pos.get(d)
        prev = cal[i - 1] if i else None
        # ① cycle start = the session after the last expiry before d; the stretch starts at that expiry's close
        e0 = max((e for e in exp_days if e < d), default=None)
        if e0 is None or prev is None:
            before.append("— (cycle start not in the loaded history)")
        elif prev == e0:
            before.append("— (first session of the cycle)")
        else:
            r = seg(e0, prev, c)
            before.append("—" if r is None else
                          f"{_pa_word(r[0])} · {r[1]} · {cal[pos[e0] + 1]:%d %b} → {prev:%d %b}, {_n_s(r[2])}")
        # ② this session: the grid's own word (it is the grid's cell), its numbers on the same basis
        if gw == "Roll":
            this.append(f"{_pa_word('Roll')} · the old month settles at the bell while its replacement opens, both "
                        "counted that day — left out of ①")
        else:
            r = seg(prev, d, c) if prev is not None else None
            this.append("—" if r is None else f"{_pa_word(gw if grid_word else r[0])} · {r[1]}")
    g["s_before"], g["s_this"] = before, this
    return g


_PA_STATE = {"Long build-up": "Long build-up", "Short build-up": "Short build-up", "Short covering": "Short covering",
             "Long unwinding": "Long unwinding", "Quiet": "Quiet (OI moved under 0.5%)", "Unclear": "Unclear (price flat)",
             "Roll": "Roll / settle (expiry: no word)"}


def _pa_hover(g: pd.DataFrame, b: dict, unit: str, contract=None, mine: pd.DataFrame | None = None,
              oi_s: pd.Series | None = None) -> pd.DataFrame:
    """The Index F&O futures tooltip (eqbtst fut_tip), one session = one candle (user, 14 Dec 2026):
      state · OI change since the cycle began + this session · the underlying over the same span ·
      OI ± this session with its dot · total open · contract listed (OI from 0) · its life in three
      runs, titled with the newest candle's dates · futures price · volume. contract = one month (mine = its own sessions, own lot); None = all months
      together (oi_s = the all-months change, expiry sessions 0), whose 'listing' is the cycle's start."""
    g = g.copy()
    h = b["hist"]
    cal = sorted(h["trade_date"])
    exp_days = sorted(h.loc[h["is_expiry"].astype(bool), "trade_date"])
    spot = b.get("spot_all")
    if spot is None or not len(spot):
        spot = h.set_index("trade_date")["spot"]
    pts = b["inst"] == "FUTIDX"
    who = "Index" if pts else f"{b['symbol']} (cash)"
    life = None
    if contract is not None and b.get("every") is not None:
        lots = b.get("lots") or {}
        ratio = (b["lot"] / lots[contract]) if b.get("lot") and lots.get(contract) else 1.0
        life = fb.contract_life(b["every"], spot, contract, ratio, b.get("adjusted"))
    cols = {c: [] for c in ("span", "t_eff", "t_lvl", "t_mkt", "t_day", "t_oi", "t_lst",
                            "t_l1", "t_l2", "t_l3", "t_r1", "t_r2", "t_r3", "t_px")}
    sp = lambda d: float(spot.get(d, np.nan))                                     # noqa: E731
    oi_now = (mine["oi"] if mine is not None else h.set_index("trade_date")["oi"])
    for r in g.itertuples():
        d = r.trade_date
        e0 = max((x for x in exp_days if x < d), default=None)
        st_ = r.state if isinstance(r.state, str) else "Unclear"
        dp = getattr(r, "d_px", np.nan)
        cols["span"].append(r.blk + (" · expiry day" if st_ == "Roll" else ""))
        cols["t_eff"].append(_PA_STATE.get(st_, st_) + ("" if pd.isna(dp) else
                             " · price up" if dp > 0 else " · price down" if dp < 0 else " · price flat"))
        # OI since the cycle began (the close of the expiry before d) · this session
        d_oi = getattr(r, "d_oi", np.nan)
        if contract is not None:
            o = oi_now.get(d, np.nan)
            o0 = oi_now.get(e0, np.nan) if e0 is not None else np.nan
            if e0 is not None and pd.isna(o0) and life and life["listed"] and life["dates"][0] > e0:
                o0, lab = 0.0, f"listing {life['dates'][0]:%a %d %b} (OI from 0)"
            else:
                lab = f"{e0:%a %d %b} close (cycle start)" if e0 is not None else "—"
            since = o - o0 if pd.notna(o) and pd.notna(o0) else np.nan
        else:
            since = float(oi_s[(oi_s.index > e0) & (oi_s.index <= d)].sum()) if e0 is not None else np.nan
            lab = f"{e0:%a %d %b} close (cycle start)" if e0 is not None else "—"
        cols["t_lvl"].append(f"{fb._sg(since)} since {lab} · {fb._sg(d_oi)} this session")
        cols["t_mkt"].append(("—" if pd.isna(sp(d)) else
                              (f"{fb.move_text(sp(d), sp(e0), pts)} since {e0:%a %d %b} close · " if e0 is not None
                               and pd.notna(sp(e0)) else "") + f"{sp(d):,.{1 if pts else 2}f} at close"))
        tot = oi_now.get(d, np.nan) if contract is not None else getattr(r, "tot", np.nan)
        base = tot - d_oi if pd.notna(tot) and pd.notna(d_oi) else np.nan
        ln = fb.lean_of(st_)
        dot = "🟢" if ln > 0 else "🔴" if ln < 0 else "⚪"
        tail = ("bullish" if ln > 0 else "bearish" if ln < 0 else "roll / settle" if st_ == "Roll" else
                "quiet" if st_ == "Quiet" else "side unclear")
        cols["t_day"].append("—" if pd.isna(d_oi) else
                             f"{dot} {fb._sg(d_oi)}" + (f" ({d_oi / base:+.1%})".replace("-", "−") if base > 0 else "")
                             + f" · {tail}")
        cols["t_oi"].append("—" if pd.isna(tot) else
                            f"{tot:,.0f} {unit} open" + (", all months" if contract is None else "")
                            + ("" if pd.isna(d_oi) else f" · {fb._sg(d_oi)} this session"))
        # the listing and three runs: a contract's own life, or (all months) the cycle so far
        if contract is not None:
            cr = fb.contract_runs(life, d, pts) if life else dict(lst="—", runs=[("", "—")] * 3, opens=None)
            cols["t_lst"].append(cr["lst"])
            runs = cr["runs"]
            if cr["opens"] is not None:
                runs = [("", f"window opens {cr['opens']:%a %d %b} ({fb.LEAD_MONTHS} month before its cycle)"),
                        ("", "—"), ("", "—")]
        elif e0 is None:
            cols["t_lst"].append("— (cycle start not in the loaded history)")
            runs = [("", "—")] * 3
        else:
            days_c = [x for x in cal if e0 < x <= d]
            lvl, acc = [], 0.0
            for x in days_c:
                acc += float(oi_s.get(x, 0.0))
                lvl.append(acc)
            ref = [float(oi_now.get(x, np.nan)) for x in days_c]
            px = [sp(x) for x in days_c]
            cols["t_lst"].append(f"{days_c[0]:%a %d %b} (after the {e0:%d %b} expiry) · {len(days_c)} "
                                 f"session{'s' if len(days_c) != 1 else ''}"
                                 + ("" if pd.isna(sp(d)) or pd.isna(sp(e0)) else
                                    f" · {who.lower() if pts else who} {fb.move_text(sp(d), sp(e0), pts)} since"))
            runs = fb.life_runs(days_c, lvl, px, 0, len(days_c) - 1, 0.0, sp(e0), pts=pts, ref=ref)
        for j in range(3):
            cols[f"t_r{j + 1}"].append(runs[j][0])
            cols[f"t_l{j + 1}"].append(runs[j][1])
        px_, dpx = getattr(r, "px", np.nan), dp
        f_ = ",.1f" if pts else ",.2f"
        cols["t_px"].append(("—" if pd.isna(px_) else format(px_, f_))
                            + ("" if pd.isna(dpx) else f" · {dpx:+{f_}} on the session".replace("-", "−")))
    for c, v in cols.items():
        g[c] = v
    # titles carry the NEWEST candle's ranges; a candle whose own differ says them in its line (eqbtst)
    names = ("1st third", "2nd third", "last third") if contract is not None else \
        ("1st third of the cycle", "2nd third of the cycle", "last third of the cycle")
    titles = []
    for j, nm in enumerate(names, 1):
        r_, l_ = f"t_r{j}", f"t_l{j}"
        last = g[r_].iloc[-1] if len(g) else ""
        diff = (g[r_] != last) & (g[r_] != "")
        g.loc[diff, l_] = g.loc[diff, r_] + " · " + g.loc[diff, l_]
        titles.append(f"{nm} ({last})" if last else nm)
    g.attrs["titles"] = titles
    g.attrs["who"] = who
    g.attrs["lst_title"] = "contract listed (OI from 0)" if contract is not None else "cycle began (all months)"
    return g


def _pa_tip(k: pd.DataFrame) -> list:
    if "t_eff" not in k:
        return []
    t = k.attrs.get("titles") or ["1st third", "2nd third", "last third"]
    return [alt.Tooltip("t_eff:N", title="state"),
            alt.Tooltip("t_lvl:N", title="OI change"),
            alt.Tooltip("t_mkt:N", title=f"{k.attrs.get('who', 'Index')}, same span"),
            alt.Tooltip("t_day:N", title="OI ± this session"),
            alt.Tooltip("t_oi:N", title="total OI at session close"),
            alt.Tooltip("t_lst:N", title=k.attrs.get("lst_title", "contract listed (OI from 0)")),
            alt.Tooltip("t_l1:N", title=t[0]), alt.Tooltip("t_l2:N", title=t[1]),
            alt.Tooltip("t_l3:N", title=t[2]),
            alt.Tooltip("t_px:N", title="futures price"),
            alt.Tooltip("vol:Q", title="volume in session (contracts)", format=",.0f")]


def _pa_cycle_line(b: dict, oi_s: pd.Series, lvl: pd.Series, px: pd.Series, unit: str, px_unit: str) -> str:
    """Cycle start to the latest close in one line, on the hover's basis (all months, today's contract,
    expiry day out). The usual growth is a NOTE, never the word; In plain words judges against it,
    so say where the two differ."""
    h = b["hist"]
    cal = sorted(h["trade_date"])
    last = cal[-1]
    e0 = max((d for d in h.loc[h["is_expiry"].astype(bool), "trade_date"] if d < last), default=None)
    if e0 is None or px.get(e0) is None or pd.isna(px.get(e0)) or pd.isna(px.get(last)):
        return ""
    start = next(d for d in cal if d > e0)
    k = sum(1 for d in cal if d >= start and not bool(h.set_index("trade_date")["is_expiry"].get(d, False)))
    chg = float(oi_s[(oi_s.index > e0) & (oi_s.index <= last)].sum())
    lz = float(lvl.get(last, np.nan))
    p0, p1 = float(px[e0]), float(px[last])
    w = fb.state_of(p1 - p0, chg, p1, lz)
    base = lz - chg
    u, cur = (" pts", "") if px_unit == "pts" else ("", "₹")
    line = (f"**This cycle** ({start:%d %b} → {last:%d %b}, {k} session{'s' if k != 1 else ''}): {_pa_word(w)} · price "
            f"{'+' if p1 >= p0 else '−'}{cur}{abs(p1 - p0):,.1f}{u} ({100 * (p1 / p0 - 1):+.2f}%) · OI {chg:+,.0f} {unit}"
            + (f" ({100 * chg / base:+.1f}%)" if base > 0 else ""))
    usual = ((b.get("usual_by_start") or {}).get(start) or {}).get(k, np.nan)
    if np.isfinite(usual) and base > 0:
        pct = 100 * chg / base
        line += (f" · :gray[OI usually grows {usual:+.1f}% by this point of a cycle — this rise is "
                 f"{'below' if pct < usual - 1 else 'above' if pct > usual + 1 else 'about'} usual"
                 "; In plain words judges against that, so its word can differ]")
    return line


def _pa_px_of(months: pd.DataFrame):
    by = {e: f.set_index("trade_date")["px"] for e, f in months.groupby("expiry")}
    return lambda c: by.get(c, pd.Series(dtype=float))


def _pa_all(b: dict, days: list, shown: list, order: list, x, candles: bool, unit: str, thin_vol: float,
            style: str) -> None:
    g = fb.all_months_path(b["months"], b["hist"], shown)
    if g.empty:
        return
    g["blk"] = [f"{d:%d %b}" for d in g["trade_date"]]
    g = g.rename(columns={"oi": "tot"}).assign(oi=lambda d: d["level"], oi0=lambda d: d["level0"])
    m, h = b["months"], b["hist"].set_index("trade_date")
    px_of = _pa_px_of(m)
    # all months: the expiry session holds the old month and its replacement side by side, and the old
    # one then settles with no trade — both halves out, so the roll cannot read as a build
    oi_s = h["d_oi"].where(~h["is_expiry"].astype(bool), 0.0).fillna(0.0)
    px_unit = "pts" if b["inst"] == "FUTIDX" else "rs"
    g = _pa_story(g, b, oi_s, h["oi"], px_of, unit, px_unit)
    g = _pa_hover(g, b, unit, None, None, oi_s)
    cyc = _pa_cycle_line(b, oi_s, h["oi"], px_of(g["expiry"].iloc[-1]), unit, px_unit)
    last = g.iloc[-1]
    base = float(last["tot"] - last["level"])
    pct = 100 * last["level"] / base if base > 0 else np.nan
    words = g[g["has"]]["state"]
    lean = words.map(fb.lean_of)
    n_up, n_dn = int((lean > 0).sum()), int((lean < 0).sum())
    w = last["state"]
    big = g["gap"].abs() > np.maximum(1.0, 0.002 * g["tot"])
    settled, traded = float(g.loc[big, "gap"].sum()), float(g["d_oi"].sum())
    st.markdown(f"**All months together** · OI {last['level']:+,.0f} {unit} since {g['blk'].iloc[0]} open"
                + (f" ({pct:+.1f}%)" if pd.notna(pct) else "")
                + (f" = **{traded:+,.0f} traded** {'−' if settled < 0 else '+'} {abs(settled):,.0f} "
                   f"{'settled at expiry' if settled < 0 else 'newly listed'} (no trade)" if big.any() else "")
                + f" · {n_up} up-sided sessions (long build / covering), {n_dn} down-sided"
                + (f" · today reads **{_WORD[w].lower()}**" if w in _FOUR else
                   " · today: expiry settlement, no word" if w == "Roll" else
                   " · today positions hardly moved" if w == "Quiet" else ""))
    if cyc:
        st.markdown(cyc)
    c1, c2 = st.columns(2)
    oi = _pa_oi(g, x, candles, unit, order, level=True)
    if oi is not None:
        c1.altair_chart(oi.properties(height=300), width="stretch", key=f"fa_pa_{b['symbol']}_all_{style}_oi")
    px, notes = _pa_price(g, x, candles, thin_vol, order)
    if px is not None:
        c2.altair_chart(px.properties(height=300), width="stretch", key=f"fa_pa_{b['symbol']}_all_{style}_px")
    if b["adjusted"] and days and days[0] <= pd.Timestamp(b["adjusted"]):
        notes.append(f"Split / bonus / demerger on {b['adjusted']:%d %b}: nothing before it — other units, so the "
                     f"window holds only {len(days)} session(s).")
    gone = [d for d in days if d in set(b["missing"])]
    if gone:
        notes.append("No F&O file for " + ", ".join(f"{d:%d %b}" for d in gone) + ".")
    if float(g["vol"].median()) < thin_vol:
        notes.append(f"Thin: {g['vol'].median():,.0f} contracts a session (median) — the words are unreliable.")
    st.caption(
        "**Left — open contracts, all months, change since the window began** (0 = the close before it). One candle "
        "per session, from where its trading started to where it ended, in that session's colour from the grid's "
        "ALL MONTHS row: green = long build, light green = covering, red = short build, pink = unwinding, grey = quiet "
        "/ unclear / expiry. **Filled = contracts added, hollow = cut.** Every candle carries its word (LB / SC / SB / "
        "LU, '·' quiet); the three biggest carry their size. A dashed grey step = a month that SETTLED at expiry — its "
        "positions left with no trade, so it is not anyone's unwinding. Why this and not one contract: a month's own "
        "OI always climbs while the roll moves positions into it (Nifty's Dec contract 20k → 185k in 20 sessions, "
        "nearly all of it from Nov); all months together cancel that. Even all months drift up inside a cycle — "
        "Nifty, last 17 cycles: median +11% by the 10th session, but anywhere from −3% to +36% (middle 60%), too "
        "wide for a 'normal' line, so none is drawn. **Right — price, the nearest month that does not expire that "
        "session** (the grid's), the exchange's own open / high / low / close; green / red = close above / below its "
        f"OPEN. OI in {unit}. " + " ".join(notes)
        + " **Hover** (anywhere in a session's column, as on Index F&O): the state · OI since the cycle began and that session · the index over the same span · total OI · when the cycle began, and the cycle so far in three runs (OI, index, word; the titles carry the latest session's dates). Description, not a forecast: the word matches the same day's price, not the next.")


_PA_SPANS = ["cycle", 5, 10, 20, 40, 60]


def _span_days(b: dict, span) -> list:
    """The page's session window: 'cycle' = since the previous monthly expiry, else the last N
    (days with no F&O file kept, so they show as gaps)."""
    days = sorted({*b["hist"]["trade_date"], *b["missing"]})
    if span == "cycle":
        return [d for d in days if b["cycle_start"] is not None and d >= b["cycle_start"]] or days[-1:]
    return days[-int(span):]


def _pa_span(where) -> object:
    """Sessions for this box: follows the page's Sessions until changed here; changing the page's
    one again brings it back in step. Set through session state (no default= beside it: Streamlit
    warns when a keyed widget gets both)."""
    page = st.session_state.get("fa_span", 10) or 10
    if st.session_state.get("_fa_pa_page") != page or st.session_state.get("fa_pa_span") not in _PA_SPANS:
        st.session_state["fa_pa_span"] = page if page in _PA_SPANS else 10
    st.session_state["_fa_pa_page"] = page
    return where.segmented_control(
        "Sessions", _PA_SPANS, key="fa_pa_span",
        format_func=lambda x: "this cycle" if x == "cycle" else f"last {x}",
        help="Starts as the page's Sessions and follows it when that changes; change it here to widen or narrow "
             "these charts alone. This cycle = since the previous monthly expiry.") or page


def _price_action(b: dict, days: list) -> None:
    t = b["today"]
    t = t[(t["oi"] > 0) | (t["vol"] > 0)].sort_values("expiry")
    if (t["expiry"] > pd.Timestamp(b["day"])).any():          # a month that settled at this close is over
        t = t[t["expiry"] > pd.Timestamp(b["day"])]
    if t.empty:
        return
    shown = [d for d in days if d in set(b["hist"]["trade_date"])]
    if not shown:
        return
    order = [f"{d:%d %b}" for d in days]
    x = _pa_x(order)
    unit = "contracts" if b["lot"] else "shares"
    thin_vol = 1000 if b["inst"] == "FUTIDX" else 100
    day = pd.Timestamp(b["day"])
    with st.container(border=True):
        h1, h3, h2 = st.columns([2.2, 2.4, 1.2], vertical_alignment="bottom")
        h1.markdown("#### Price action")
        span = _pa_span(st)
        days = _span_days(b, span)
        shown = [d for d in days if d in set(b["hist"]["trade_date"])]
        order = [f"{d:%d %b}" for d in days]
        x = _pa_x(order)
        if not shown:
            st.caption("No session with a file in this window.")
            return
        states = fb.month_states(b["months"], shown, n=10)
        mode = _pick(h3, "fa_pa_mode", "OI shown", list(_PA_MODES), _PA_MODES[0], label_visibility="collapsed",
                     help="All months = every listed month together, as the change since the window began: a position "
                          "moved from the near month to the next is −1 and +1 here, so the roll's ramp is gone and each "
                          "candle is that session's own word. Each contract = one month's own open contracts — a new "
                          "month always climbs while positions roll into it.") or _PA_MODES[0]
        style = _pick(h2, "fa_pa_style", "Chart", list(_PA_STYLES), "Candles", label_visibility="collapsed",
                      help="Candles = one per session for the price (the exchange's open / high / low / close) and "
                           "for open contracts (previous session's level to this one). Line = closes only.") or "Candles"
        candles = style == "Candles"
        if mode == _PA_MODES[0]:
            _pa_all(b, days, shown, order, x, candles, unit, thin_vol, style)
            return
        cols = st.columns(min(2, len(t)))
        for i, (row, col) in enumerate(zip(t.head(2).to_dict("records"), cols)):
            e = row["expiry"]
            g = fb.contract_path(b["months"], shown, e, states)
            if g.empty:
                continue
            g["blk"] = [f"{d:%d %b}" for d in g["trade_date"]]
            if "oi_c" in g:                # this contract in its OWN lot (revised-lot series)
                g = g.assign(oi=g["oi_c"], d_oi=g["d_oi_c"], oi0=g["oi_c"] - g["d_oi_c"])
            mine = b["months"][b["months"]["expiry"] == e].set_index("trade_date")
            if "oi_c" in mine:
                mine = mine.assign(oi=mine["oi_c"], d_oi=mine["d_oi_c"])
            st_e = fb.month_states(b["months"], sorted(b["hist"]["trade_date"]), n=10)
            st_e = st_e[st_e["expiry"] == e].set_index("trade_date")["state"] if len(st_e) else pd.Series(dtype=object)
            rolly = st_e.eq("Roll") | (st_e.index == e)
            # this contract alone: its own OI and its own price for all three stretches
            g = _pa_story(g, b, mine["d_oi"].fillna(0.0), mine["oi"], lambda _c, p=mine["px"]: p, unit,
                          "pts" if b["inst"] == "FUTIDX" else "rs", roll=rolly)
            g = _pa_hover(g, b, unit, e, mine)
            ends = e == day
            w = row.get("state", "Unclear")
            if "oi_c" in row:
                row = {**row, "oi": row["oi_c"], "d_oi": row["d_oi_c"]}
            pct = 100 * row["d_oi"] / (row["oi"] - row["d_oi"]) if pd.notna(row["d_oi"]) and row["oi"] - row["d_oi"] > 0 \
                else np.nan
            head = (f"**{e:%d %b} futures**" + (" · :orange[expires today]" if ends else "")
                    + (f" · OI {row['d_oi']:+,.0f} {unit} today" + (f" ({pct:+.1f}%)" if pd.notna(pct) else "")
                       if pd.notna(row["d_oi"]) else "")
                    + (f" · price {row['d_px_pct']:+.2f}%" if pd.notna(row.get("d_px_pct")) else
                       " · :orange[did not trade today]")
                    + (" · :orange[settles today — closing it is the calendar, not a view]" if ends else
                       " · reads **roll** (positions moving to the next month)" if w == "Roll" else
                       f" · reads **{_WORD[w].lower()}**" if w in _FOUR else
                       " · positions hardly moved (under 0.5%)" if w == "Quiet" else ""))
            with col:
                st.markdown(head)
                oi = _pa_oi(g, x, candles, unit, order)
                if oi is not None:
                    st.altair_chart(oi, width="stretch", key=f"fa_pa_{b['symbol']}_{e:%Y%m%d}_{style}_oi")
                px, notes = _pa_price(g, x, candles, thin_vol, order)
                if px is not None:
                    st.altair_chart(px, width="stretch", key=f"fa_pa_{b['symbol']}_{e:%Y%m%d}_{style}_px")
                else:
                    st.caption("Did not trade in these sessions: no price to draw.")
                med = float(g["vol"].median()) if len(g) else 0.0
                if med < thin_vol:
                    notes.append(f"Thin contract: {med:,.0f} contracts a session (median) — few trades behind each "
                                 "candle, its high / low can be one print.")
                if b["adjusted"] and days and days[0] <= pd.Timestamp(b["adjusted"]):
                    notes.append(f"Split / bonus / demerger on {b['adjusted']:%d %b}: no candles before it — the "
                                 "price and the OI were in other units.")
                gone = [d for d in days if d in set(b["missing"])]
                if gone:
                    notes.append("No F&O file for " + ", ".join(f"{d:%d %b}" for d in gone) + ": no candle there.")
                if notes:
                    st.caption(" ".join(notes))
        st.caption(
            ("**Candles: one per session.** **Open contracts** (upper panel): each candle runs from the previous "
             "session's level to this one, coloured by the grid's word for that month (the near / next row above) — "
             "**filled = contracts added** (long / short build), **hollow = contracts cut** (covering / unwinding), "
             "dark grey = roll or expiry. No wicks: the evening file has one OI figure a session, nothing inside it. "
             "Labels = the window's three biggest named moves. **Price** (lower panel): the exchange's own open, high, "
             "low and close for the session — real tick extremes, not samples. Green = closed above its OPEN, red = "
             "below; the word above judges the close against the PREVIOUS close, so a gap-up day that sold off reads "
             "red here and can still be long build there (hover: 'open vs previous close'). 'high' / 'low' = the "
             "window's extremes. " if candles else
             "**Line: closes only.** Upper: open contracts at each close, dots coloured by the grid's word. Lower: the "
             "futures close, dot green / red by the change on the previous close; the grey bar behind each is the "
             "session's high–low. ")
            + f"OI in {unit}. A contract that was not listed yet, or a day with no file, has no candle. "
              "Each panel follows ONE contract, so no roll stitches two months into a fake jump. **Hover** (anywhere in a session's column, as on Index F&O): the state · OI since the cycle began and that session (this contract, its own lot) · the underlying over the same span · total open · **contract listed (OI from 0)** and how many were open when its build-up window opened (the previous contract's expiry − 1 month) · **its life in three runs** to that session (OI, underlying move, word; 'roll' = the run holds the previous contract's last 5 sessions, part of its OI moved over). Description, not a "
              "forecast: on this page's own tests the word matches the same day's price, not the next.")
_TIP_CSS = """<style>
.fal{position:relative;display:block}
.fah{border-bottom:1px dotted #8b98a5;cursor:help}
.fah>.fat{display:none;position:absolute;left:0;top:100%;z-index:9999;max-width:640px;
padding:8px 12px;border-radius:6px;background:#22303f;color:#f2f5f8;font-size:13px;
font-weight:400;line-height:1.45;border:1px solid #5b6b7b;white-space:normal}
.fah:hover>.fat,.fah:focus>.fat{display:block}
</style>"""
_RANK_STYLE = ("color:#4da3ff;font-weight:700;display:inline-block;min-width:3.2em;"
               "font-variant-numeric:tabular-nums")
_KIND_COL = dict(zip(fx.KINDS, _FOUR_COL))
_HOVER_UP, _HOVER_DN = "#3dd68c", "#ff6b6b"       # readable on the hover box's dark fill
_WIN_WORD = {"cycle": "this cycle", 20: "last 20 sessions", 60: "last 60 sessions", 120: "last 120 sessions"}


def _kind(k: str, txt: str | None = None) -> str:
    return f'<span style="color:{_KIND_COL.get(k, "#9aa4b2")};font-weight:700">{txt or k}</span>'


def _x(v) -> str:
    # truncated, not rounded: 2.96 must not read '3.0×' beside a '3× or more' list
    return f"{np.floor(v * 10) / 10:.1f}×"


def _pick(where, key: str, label: str, opts: list, default, **kw):
    """A segmented control whose remembered value may have left the options (another index):
    forget it rather than let Streamlit error."""
    if st.session_state.get(key, default) not in opts:
        st.session_state.pop(key, None)
    return where.segmented_control(label, opts, default=default, key=key, **kw)


def _window_days(b: dict, sess: pd.DataFrame, win) -> list:
    days = sorted(sess["trade_date"])
    if win == "cycle":
        cs = b.get("cycle_start")
        return [d for d in days if cs is not None and d >= pd.Timestamp(cs)] or days[-1:]
    return days[-int(win):]


def _money_box(b: dict, stock: bool) -> None:
    data = cached_futures_sessions(b["day"], b["symbol"])
    if not data or data["flows"].empty:
        return
    labels = data["labels"]
    allb = fx.all_label(data)
    nm = _name(b["symbol"])
    with st.container(border=True):
        if stock:
            st.markdown(f"#### Futures money by session — {b['symbol']} future")
            bucket = b["symbol"]
        else:
            st.markdown(f"#### Futures money by session — {nm} future")
            # the index future itself first and by default (user, 6 Dec 2026: "I'm in index future,
            # why is it showing stock futures"); the constituents' own futures are a choice, named so
            opts = [fx.INDEX_BUCKET, *labels, allb] if labels else [fx.INDEX_BUCKET]
            show = {fx.INDEX_BUCKET: f"{nm} future", **{lb: f"{lb} stocks" for lb in labels},
                    **({allb: f"{allb} stocks"} if allb else {})}
            bucket = _pick(st, "fa_mb_src", "Whose futures", opts, fx.INDEX_BUCKET, format_func=show.get, help=(
                f"{nm} future = the index future itself (the contracts on this page). "
                + (f"The others add up the futures of {nm}'s OWN STOCKS, session by session — a different market: "
                   f"{', '.join(labels)} = the heaviest names, the next ones and the tail (DCM's dated basket, the "
                   f"one in force each session); {allb} = all of them." if labels else
                   "DCM keeps no stock basket for this index, so only the future itself."))) or fx.INDEX_BUCKET
        single = stock or bucket == fx.INDEX_BUCKET
        sess = fx.bucket_frame(data, bucket)
        if sess.empty:
            st.info("Nothing to compare yet.")
            return
        if single:
            sym = b["symbol"]
            w = fx.single_words(data["flows"], sym, b["lot"])
            sess = sess.merge(w, on="trade_date", how="left")
            sess["word"] = sess["word"].fillna("Unclear")
            sess["lean"] = sess["word_lean"].fillna(0).astype(int)      # the side filter follows the word
            # before a split / bonus the lot was another lot: today's lot would misstate those contracts
            adj = [d for s_, d in data.get("adjusted", ()) if s_ == sym]
            if adj:
                sess.loc[sess["trade_date"] < max(adj), "contracts"] = np.nan
            title = f"{nm} future" if not stock else f"{sym} future"
        else:
            title = f"{show[bucket]} — futures of {nm}'s own stocks"
        frames = {lbl: fx.bucket_frame(data, lbl) for lbl in labels} if (not single and bucket == allb) else {}
        st.markdown(_TIP_CSS, unsafe_allow_html=True)
        with st.expander(f"{title} — detail: what was done each session"):
            _kinds_detail(b, data, sess, title, single)
        with st.expander(f"📊 Rank every session — {title}, top 5 / 10 / 20 / 50, this cycle or the last 20 / 60 / "
                         "120 sessions", expanded=True):
            _rank_box(b, data, sess, title, fx.bucket_split(frames) if frames else {}, single)


def _single_line(r, b: dict, today) -> str:
    """One session of ONE future (the index's, or a stock's): the board's own word, rupees and
    contracts — no bullish-vs-bearish sum, nothing to split."""
    when = "today" if r["trade_date"] == today else f"{r['trade_date']:%a %d %b}"
    word = r.get("word") or "Unclear"
    up = fb.lean_of(word)
    c = _UP if up > 0 else _DN if up < 0 else None
    wtxt = _WORD.get(word, word)
    wtxt = {"·": "quiet (OI moved under 0.5%)", "?": "side unclear (price flat or untraded)"}.get(wtxt, wtxt)
    wd = f'<span style="color:{c};font-weight:700">{_dot(up)} {wtxt}</span>' if c else f"{_dot(up)} {wtxt}"
    xs = (f"{_x(r['x'])} the usual session" if pd.notna(r.get("x")) else
          "no yardstick yet (fewer than 30 earlier sessions)")
    ct = r.get("contracts")
    ctxt = f" ({ct:+,.0f} contracts)" if ct is not None and pd.notna(ct) else ""
    tip = ""
    if ct is not None and pd.notna(ct):
        tip += (f"Open interest, all months together, {'rose' if r['net'] > 0 else 'fell'} by {abs(ct):,.0f} contracts"
                + (f" (lot {b['lot']:,})" if b["lot"] else "")
                + f", worth ₹{abs(r['net']):,.0f} Cr at the near month's close. ")
    if pd.notna(r.get("vol")):
        tip += f"{r['vol']:,.0f} contracts traded. "
    tip += ("Word = price × OI, the same rule as the ALL MONTHS row of the grid above: long build = price up, OI up · "
            "short build = down, up · covering = up, down · unwinding = down, down.")
    s = (f"**{when} · ₹{abs(r['net']):,.0f} Cr net {'opened' if r['net'] > 0 else 'closed'}** — {wd} · "
         f'<span class="fah" tabindex="0">{xs}{ctxt}<span class="fat">{tip}</span></span>')
    if pd.notna(r["move"]):
        mv = format(r["move"], "+.2f") + "%"
        s += f" · future {f':green[{mv}]' if r['move'] > 0 else f':red[{mv}]' if r['move'] < 0 else mv} that session"
    if r["trade_date"].weekday() >= 5:
        s += " · :gray[special weekend session (Muhurat / budget day): short hours]"
    thin = 1000 if b["inst"] == "FUTIDX" else 100
    if pd.notna(r.get("vol")) and r["vol"] < thin:
        s += f" · :orange[thin: {r['vol']:,.0f} contracts traded, the × is unreliable]"
    if pd.notna(r.get("rank")):
        s = f'<span style="{_RANK_STYLE}">{int(r["rank"])} →</span> ' + s
    return f'<span class="fal">{s}</span>'


def _line(r, split: dict, today) -> str:
    word = "opened" if r["net"] > 0 else "closed"
    when = "today" if r["trade_date"] == today else f"{r['trade_date']:%a %d %b}"
    xs = (f"{_x(r['x'])} the usual session" if pd.notna(r.get("x")) else
          "no yardstick yet (fewer than 30 earlier sessions)")
    gross = r["bull"] + r["bear"]
    w, two = fx.verdict(r["bull"], r["bear"])
    col = (lambda s: f":green[{s}]") if r["lean"] > 0 else (lambda s: f":red[{s}]") if r["lean"] < 0 else (lambda s: s)
    if gross <= 0:
        verdict = ":gray[side can't be told: prices flat or untraded]"
    elif two:
        verdict = ":gray[two-sided]" + (f", slightly {col(w)}" if r["lean"] else "")
    else:
        verdict = f"leans {col(f'**{w}**')}"
    kinds = sorted(((k, abs(r[k])) for k in fx.KINDS), key=lambda kv: -kv[1])
    tip = [f"{_kind(k)} ₹{v:,.0f} Cr · {'bullish' if k in fx.BULL else 'bearish'}" for k, v in kinds if v >= 0.5]
    if abs(r["unclear"]) >= 0.5:
        tip.append(f"price flat (under {fx.PX_FLOOR}%) or untraded: ₹{abs(r['unclear']):,.0f} Cr "
                   f"{'opened' if r['unclear'] > 0 else 'closed'}, no side")
    if r["top"]:
        tip.append("<b>Biggest stocks</b><br>" + "<br>".join(
            f"{s} · {_kind(k) if k in fx.KINDS else 'no side'} ₹{abs(v):,.0f} Cr" for s, k, v in r["top"]))
    sp = split.get(r["trade_date"])
    if sp:
        same = [(lb, (bu - be) * np.sign(r["lean"])) for lb, bu, be in sp]
        drove = max(same, key=lambda kv: kv[1])
        drove = drove[0] if drove[1] > 0 else None
        rows = []
        for lb, bu, be in sp:
            ln = bu - be
            c = _HOVER_UP if ln > 0 else _HOVER_DN if ln < 0 else "#9aa4b2"
            rows.append(f"<b>{lb}</b> · bullish ₹{bu:,.0f} vs bearish ₹{be:,.0f} · <span style=\"color:{c};"
                        f"font-weight:700\">{'bullish' if ln > 0 else 'bearish' if ln < 0 else 'even'} "
                        f"₹{abs(ln):,.0f}</span>" + (" ← most of it" if lb == drove else ""))
        tip.append("<b>By bucket</b><br>" + "<br>".join(rows))
    tip.append(f"{r['moved']} of {r['members']} futures changed positions. Bullish = long build + short covering, "
               "bearish = short build + long unwind, each from a stock's OI change (all months) against its OWN "
               "near-month futures move.")
    sums = f"bullish ₹{r['bull']:,.0f} vs bearish ₹{r['bear']:,.0f} Cr"
    s = (f"**{when} · ₹{abs(r['net']):,.0f} Cr net {word}** — {xs} · {verdict}: "
         f'<span class="fah" tabindex="0">{sums}<span class="fat">{"<br>".join(tip)}</span></span>')
    if pd.notna(r["move"]):
        mv = format(r["move"], "+.2f") + "%"
        s += f" · futures {f':green[{mv}]' if r['move'] > 0 else f':red[{mv}]' if r['move'] < 0 else mv} that session"
    if r["trade_date"].weekday() >= 5:
        s += " · :gray[special weekend session (Muhurat / budget day): short hours]"
    if r["members"] and r["have"] < fx.COVER_WARN * r["members"]:
        s += f" · :orange[only {r['have']} of {r['members']} stocks could be compared]"
    if "rank" in r and pd.notna(r.get("rank")):
        s = f'<span style="{_RANK_STYLE}">{int(r["rank"])} →</span> ' + s
    return f'<span class="fal">{s}</span>'


def _rank_box(b: dict, data: dict, sess: pd.DataFrame, bucket: str, split: dict,
              single: bool = False) -> None:
    c1, c2, c3, c4 = st.columns([2, 3, 2.2, 2.2])
    n = _pick(c1, "fa_mb_n", "Show top", list(fx.RANK_TOP), 5) or 5
    by = _pick(c2, "fa_mb_by", "Rank by", list(fx.RANK_BY), "x", format_func=fx.RANK_BY.get, help=(
        f"× = the session's net rupees against the median of the {fx.YARD_N} ordinary sessions before it "
        "(expiry days left out): fair across quiet and busy months. Most rupees = the raw size.")) or "x"
    side = _pick(c3, "fa_mb_side", "Side", list(fx.RANK_SIDE), "both", format_func=fx.RANK_SIDE.get, help=(
        "Bullish = long build or short covering; bearish = short build or long unwinding (quiet and unclear "
        "sessions are in neither). Ranked 1.. among themselves." if single else
        "Bullish = sessions whose long build + short covering beat short build + long unwind; bearish the "
        "other way. Ranked 1.. among themselves.")) or "both"
    win = _pick(c4, "fa_mb_win", "Sessions", list(fx.WINDOWS), 20, format_func=_WIN_WORD.get) or 20
    days = _window_days(b, sess, win)
    rows = fx.ranked(sess, days, by, side)
    sw = {"both": "", "bull": "bullish ", "bear": "bearish "}[side]
    what = "most unusual" if by == "x" else "biggest"
    shown = rows.head(int(n))
    st.markdown(f"**📊 The {len(shown)} {what} {sw}sessions in {bucket} — {_WIN_WORD[win]}**")
    today = pd.Timestamp(b["day"])
    if shown.empty:
        st.caption(f"Nothing to rank: no {sw}session of ₹{fx.MIN_CR:.0f} Cr or more"
                   + (" with a yardstick (30 earlier ordinary sessions — new to F&O, or the bucket was re-cut); "
                      "'most rupees' ranks by size without one" if by == "x" else "") + " in the window.")
    for r in shown.sort_values(["trade_date", "rank"], ascending=[False, True]).to_dict("records"):
        st.markdown(_single_line(r, b, today) if single else _line(r, split, today), unsafe_allow_html=True)
    if len(rows) > len(shown):
        st.caption(f":gray[{len(rows) - len(shown)} more ranked below these — pick a bigger top.]")
    w = sess[sess["trade_date"].isin(days)]
    exp = w[w["is_expiry"]]
    gap = w[w["after_gap"]]
    notes = []
    if len(exp):
        notes.append("Not ranked — expiry day" + ("s " if len(exp) > 1 else " ") + ", ".join(
            f"{d:%d %b} (₹{abs(v):,.0f} Cr net {'opened' if v > 0 else 'closed'})" for d, v in zip(exp["trade_date"], exp["net"]))
            + ": the old month settles at the bell instead of being closed while the rolled side opens in the next, "
              "so an expiry day runs ~3× an ordinary one (Nifty Top 10 stocks, 2023–26: median ₹2,172 vs ₹628 Cr) "
              "whatever anyone meant; the grid above calls it 'roll' for the same reason.")
    if len(w) and w["trade_date"].max() == today and w.iloc[-1]["have"] == 0 and not w.iloc[-1]["after_gap"]:
        notes.append(f"{today:%d %b} is not compared: "
                     + ("an ex-date (split / bonus / demerger, or an open more than 25% from the close) changes what "
                        "a share of OI is, or there was no row the session before." if single else
                        "none of the bucket's futures had a row the session before."))
    if not single and len(w):
        m = sess["members"].where(sess["members"] > 0).ffill()
        cut = sess.loc[(m != m.shift()) & m.shift().notna(), ["trade_date"]].assign(a=m.shift(), b=m)
        cut = cut[cut["trade_date"] <= max(days)]
        cut = cut[cut["trade_date"] > min(days) - pd.Timedelta(days=120)]      # still shaping × in the window
        notes.extend(f"The index was re-cut on {d:%d %b %Y}: this position went from {int(a)} to {int(b_)} stocks, "
                     "so × counts only the sessions since (no × until 30 of them)." for d, a, b_ in
                     zip(cut["trade_date"], cut["a"], cut["b"]))
    if len(gap):
        lo, hi = min(days), max(days)
        gone = [d for d in data["missing"] if lo <= d <= hi]
        notes.append(("No F&O file for " + ", ".join(f"{d:%d %b}" for d in gone) if gone else
                      "A session in the window follows a day with no F&O file")
                     + ": the session after a missing file is not compared across the gap.")
    if single:
        st.caption(
            "Newest first; the number before → is the rank, 1 = the top of the window (ties go to the newer session)"
            + (f", among {fx.RANK_SIDE[side]} sessions only" if side != "both" else "") + ". "
            f"× = the session's change in open interest (all months together, in ₹ at the near month's close) against "
            f"the median of the {fx.YARD_N} ordinary sessions before it ({fx.YARD_MIN} at least; earlier ones are not "
            "ranked by ×); 3× or more = the ⚡ list in the detail above. A month that expired leaves both sides of the "
            "comparison; a month listed today counts as new. The word is the grid's own (ALL MONTHS row). "
            f"Sessions under ₹{fx.MIN_CR:.0f} Cr are not listed. " + " ".join(notes) +
            " **Never a forecast:** on the Nifty and Bank Nifty futures, Jan 2023 – Dec 2026 (~850 sessions each), "
            "the word had the index's same-day sign 96–97% of the time and the next day's 49–53% (up days 52–53%). "
            "After a 3× session the next day moved more on Nifty (median 0.55% vs 0.45%) and LESS on Bank Nifty "
            "(0.39% vs 0.48%): no rule. The word describes the day's price; it does not lead it.")
        return
    st.caption(
        "Newest first; the number before → is the rank, 1 = the top of the window (ties go to the newer session)"
        + (f", among {fx.RANK_SIDE[side]} sessions only" if side != "both" else "") + ". "
        f"× = the session's net rupees against the median of the {fx.YARD_N} ordinary sessions before it ({fx.YARD_MIN} "
        "at least; earlier ones are not ranked by ×); 3× or more = the ⚡ list in the detail above. Rupees = change in "
        "open interest (all months together, in shares) × the near month's close, stock by stock; a month that "
        "expired leaves both sides of the comparison, a month listed today counts as new. Sessions under "
        f"₹{fx.MIN_CR:.0f} Cr are not listed. 'Net opened / closed' = new positions minus closed ones; 'bullish vs "
        f"bearish' adds the four kinds by which way each stock's own future moved; a gap under "
        f"{fx.TWO_SIDED:.0%} of the two together reads 'two-sided'. 'Futures' = the bucket's stocks' near-month moves, "
        "equal-weighted (DCM keeps no index weights), or the future itself. A stock on its split / bonus / "
        "demerger ex-date, or with no row the session before, is left out of that session. "
        + " ".join(notes) +
        " **Never a forecast:** tested Jan 2023 – Dec 2026 on Nifty and Bank Nifty buckets (~970 sessions), the lean "
        "had the index's same-day sign 74–86% of the time and the next day's 49–53% (up days 52–53%); sessions at 3× "
        "or more were followed by no bigger move. Positioning follows the price; it does not lead it.")


def _kinds_detail(b: dict, data: dict, sess: pd.DataFrame, bucket: str, single: bool = False) -> None:
    win = st.session_state.get("fa_mb_win", 20)
    days = _window_days(b, sess, win if win in fx.WINDOWS else 20)
    h = sess[sess["trade_date"].isin(days)].copy()
    if h.empty:
        return
    h["blk"] = [f"{d:%d %b}" for d in h["trade_date"]]
    order = h["blk"].tolist()
    if single:
        _single_detail(b, sess, h, order, bucket, days, win)
        return
    long = h.melt(id_vars=["blk", "trade_date", "net", "is_expiry"], value_vars=list(fx.KINDS),
                  var_name="kind", value_name="cr")
    long["side_cr"] = np.where(long["kind"].isin(fx.BULL), long["cr"].abs(), -long["cr"].abs())
    long = long[long["cr"].abs() > 0]
    x = alt.X("blk:O", title=None, sort=order, scale=alt.Scale(domain=order),
              axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap=True))
    st.markdown(f"**{bucket} — ₹ Cr per session: bullish kinds above the line, bearish below** · ◆ = net opened (+) "
                "or closed (−)")
    bars = alt.Chart(long).mark_bar().encode(
        x=x, y=alt.Y("side_cr:Q", title=None, stack="zero", axis=alt.Axis(format=",.0f", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=list(fx.KINDS), range=_FOUR_COL),
                        legend=alt.Legend(orient="bottom")),
        order=alt.Order("kind:N"),
        tooltip=[alt.Tooltip("blk:N", title="session"), alt.Tooltip("kind:N"),
                 alt.Tooltip("cr:Q", title="₹ Cr (− = closed)", format="+,.0f"),
                 alt.Tooltip("is_expiry:N", title="expiry day")])
    net = alt.Chart(h[["blk", "net"]]).mark_point(shape="diamond", filled=True, size=60, color="#ffd54f").encode(
        x=x, y="net:Q", tooltip=[alt.Tooltip("blk:N", title="session"), alt.Tooltip("net:Q", title="net ₹ Cr", format="+,.0f")])
    st.altair_chart(alt.layer(bars, net).properties(height=260), width="stretch")
    st.caption("Light colours = positions closed (covering, unwinding), dark = opened. Expiry days run ~3× an "
               "ordinary session for mechanical reasons (settlement and roll), whatever the colours say.")
    u = fx.unusual(sess, days)
    st.markdown(f"**⚡ Unusual sessions — {bucket}, newest first** ({len(u)})")
    if u.empty:
        st.caption(f"None at {fx.SHARP_X:.0f}× the usual session in {_WIN_WORD.get(win, 'the window')}.")
    today = pd.Timestamp(b["day"])
    for r in u.to_dict("records"):
        big = max(fx.KINDS, key=lambda k: abs(r[k]))
        when = "today" if r["trade_date"] == today else f"{r['trade_date']:%a %d %b}"
        st.markdown(f"- **{when}** — ₹{abs(r['net']):,.0f} Cr net {'opened' if r['net'] > 0 else 'closed'} "
                    f"({_x(r['x'])} the usual session); biggest part {_kind(big)} ₹{abs(r[big]):,.0f} Cr",
                    unsafe_allow_html=True)


def _single_detail(b: dict, sess: pd.DataFrame, h: pd.DataFrame, order: list, title: str, days: list, win) -> None:
    h = h.assign(who=h["word"].where(h["word"].isin(_FOUR), "quiet / unclear"))
    h.loc[h["is_expiry"], "who"] = "expiry day (roll)"
    x = alt.X("blk:O", title=None, sort=order, scale=alt.Scale(domain=order),
              axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap=True))
    st.markdown(f"**{title} — ₹ Cr of positions opened (+) or closed (−) per session**, coloured by the grid's word")
    st.altair_chart(alt.Chart(h[["blk", "net", "who", "contracts", "x", "is_expiry"]]).mark_bar().encode(
        x=x, y=alt.Y("net:Q", title=None, axis=alt.Axis(format=",.0f", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("who:N", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
            domain=[*_FOUR, "quiet / unclear", "expiry day (roll)"], range=[*_FOUR_COL, "#8a93a3", "#5c6470"])),
        tooltip=[alt.Tooltip("blk:N", title="session"), alt.Tooltip("who:N"),
                 alt.Tooltip("net:Q", title="₹ Cr", format="+,.0f"),
                 alt.Tooltip("contracts:Q", title="contracts", format="+,.0f"),
                 alt.Tooltip("x:Q", title="× usual", format=".1f"),
                 alt.Tooltip("is_expiry:N", title="expiry day")]).properties(height=240), width="stretch")
    st.caption("Expiry days are grey: the old month settles while the rolled side opens, ~3× an ordinary session "
               "whatever anyone meant.")
    u = fx.unusual(sess, days)
    st.markdown(f"**⚡ Unusual sessions — {title}, newest first** ({len(u)})")
    if u.empty:
        st.caption(f"None at {fx.SHARP_X:.0f}× the usual session in {_WIN_WORD.get(win, 'the window')}.")
    today = pd.Timestamp(b["day"])
    for r in u.to_dict("records"):
        when = "today" if r["trade_date"] == today else f"{r['trade_date']:%a %d %b}"
        wd = _WORD.get(r.get("word"), "?")
        st.markdown(f"- **{when}** — ₹{abs(r['net']):,.0f} Cr net {'opened' if r['net'] > 0 else 'closed'} "
                    f"({_x(r['x'])} the usual session) · {_dot(fb.lean_of(r.get('word')))} {wd}")


# ── month table, roll, carry ────────────────────────────────────────────────────────────
def _months(b: dict) -> None:
    t = b["today"]
    t = t[(t["oi"] > 0) | (t["vol"] > 0)]
    if t.empty:
        return
    st.markdown("#### Month by month, today")
    if "oi_c" in t:
        t = t.assign(oi=t["oi_c"], d_oi=t["d_oi_c"])
    over = t["expiry"] <= pd.Timestamp(b["day"])                # settled at this close: last, and named so
    t = pd.concat([t[~over], t[over]])
    v = pd.DataFrame({
        "Contract": [f"{e:%d %b %Y}" + (" · settled" if e <= pd.Timestamp(b["day"]) else "") for e in t["expiry"]],
        "Sessions left": [("" if ob.sessions_known(e) else "~") + str(int(n)) for e, n in zip(t["expiry"], t["left"])],
        "Who": [f"{_dot(i)} {_WORD[s]}" for i, s in zip(t["lean"], t["state"])],
        "Close": t["px"], "Change": t["d_px"], "Change %": t["d_px_pct"], "Over spot": t["basis"],
        "OI": t["oi"], "OI change": t["d_oi"], "Share of OI %": 100 * t["share"], "Volume": t["vol"]})
    if "lot_m" in t and t["lot_m"].nunique() > 1:
        v.insert(1, "Lot", t["lot_m"].astype("Int64").to_numpy())
    cc = st.column_config
    f = {"Close": "%,.2f", "Change": "%+,.2f", "Change %": "%+.2f", "Over spot": "%+,.2f", "OI": "%,.0f",
         "OI change": "%+,.0f", "Share of OI %": "%.1f", "Volume": "%,.0f"}
    tip = {"Close": "Blank when the month did not trade: its file price is an old one.",
           "OI": "In this month's own contracts (its own lot).",
           "Over spot": "Future minus the official close. Since 3 Aug 2026 that close is an auction price, struck at "
                        "another moment, so a few points either way mean nothing."}
    st.dataframe(v, hide_index=True, width="stretch", height="content", placeholder="—",
                 column_config={k: cc.NumberColumn(k, format=x, help=tip.get(k)) for k, x in f.items()})


def _roll(b: dict) -> None:
    q, t, h = b["curve"], b["today"], b["hist"]
    if len(q) < 3 or t.empty:
        return
    front = t["expiry"].iloc[0]
    m = b["months"]
    mine = h[h["first_expiry"] == front]
    cal = sorted(m["trade_date"].unique())
    left0 = int(t["left"].iloc[0])
    cur = pd.DataFrame({"left": [left0 + sum(1 for x in cal if x > d) for d in mine["trade_date"]],
                        "rolled": mine["rolled"].to_numpy()})
    cur = cur[cur["left"] <= int(q["left"].max())]
    st.markdown("#### Roll — how much has moved to later months, against the last "
                f"{int(q['n'].max())} expiries")
    xs = alt.X("left:Q", title="sessions left to expiry", scale=alt.Scale(reverse=True, domain=[0, int(q["left"].max())], nice=False),
               axis=alt.Axis(tickMinStep=1, format="d"))
    y = alt.Y("rolled:Q", title=None, axis=alt.Axis(format="%", minExtent=_Y_W, maxExtent=_Y_W))
    band = alt.Chart(q).mark_area(opacity=0.25, color="#9aa4b2").encode(
        x=xs, y=alt.Y("lo:Q", title=None, axis=alt.Axis(format="%", minExtent=_Y_W, maxExtent=_Y_W)), y2="hi:Q")
    mid = alt.Chart(q).mark_line(color="#9aa4b2", strokeDash=[4, 4]).encode(x=xs, y="mid:Q", tooltip=[
        "left:Q", alt.Tooltip("mid:Q", title="usual", format=".0%"), alt.Tooltip("lo:Q", title="low (20%)", format=".0%"),
        alt.Tooltip("hi:Q", title="high (80%)", format=".0%")])
    layers = [band, mid]
    if len(cur):
        layers.append(alt.Chart(cur).mark_line(color="#f5b041", strokeWidth=3, point=alt.OverlayMarkDef(size=40, color="#f5b041"))
                      .encode(x=xs, y=y, tooltip=["left:Q", alt.Tooltip("rolled:Q", title="this contract", format=".0%")]))
    st.altair_chart(alt.layer(*layers).properties(height=240), width="stretch")
    st.caption(("Orange = this contract" if len(cur) else
                f"This contract ({front:%d %b}) has {left0} sessions left: the line starts at {int(q['left'].max())}")
               + " · dashed = the usual path · band = the middle 60% of past expiries. Faster or slower than usual says "
                 "how many are staying in, not which way they lean.")


def _carry(b: dict, days: list) -> None:
    h = b["hist"].tail(max(40, len(days)))
    parts = [("Carry % a year (next ÷ near month)", "carry", "+.1f"), ("Open contracts, all months", "oi", ",.0f"),
             ("Future over spot (points)", "basis", "+,.1f")]
    if h["carry"].notna().sum() < 2 and h["oi"].notna().sum() < 2:
        return
    st.markdown("#### Through the sessions")
    for box, (title, col, fmt) in zip(st.columns(3), parts):
        d = h[["trade_date", col]].dropna()
        if len(d) < 2:
            box.caption(f"**{title}** — not enough sessions with a price.")
            continue
        v0, v1 = float(d[col].iloc[-2]), float(d[col].iloc[-1])
        box.caption(f"**{title}** · {format(v1, fmt)} · {format(v1 - v0, '+' + fmt.lstrip('+'))} on the day")
        box.altair_chart(alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=18), color="#f5b041").encode(
            x=alt.X("trade_date:T", title=None, axis=alt.Axis(format="%d %b", tickCount=5)),
            y=alt.Y(f"{col}:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format="~s" if col == "oi" else fmt)),
            tooltip=[alt.Tooltip("trade_date:T", title="session", format="%a %d %b"),
                     alt.Tooltip(f"{col}:Q", title=title, format=fmt)]).properties(height=160), width="stretch")


def _caveat(b: dict) -> None:
    st.caption("⚠️ **What this can and cannot tell.** Tested on every session of Jan 2022 – Nov 2026 (1,217 per "
               "index). **Who did what:** after a long build Nifty rose next day 56% of the time and after a short "
               "build 46%, against 53% on any day — neither stands out from chance (t +0.1 and −1.7); on Bank Nifty "
               "52% and 55% against 53%. **Carry** says nothing about the next day (rank 0.00 / −0.02) or the next "
               "week (−0.09 / −0.08, t −1.4 / −1.2). It sat between 2% and 9% on nine days in ten, so a level like "
               "'6.5% = bullish' describes almost half of all days. Read this page for where positions are and how "
               "the roll is going, not for tomorrow's direction.")


# ── all stocks ──────────────────────────────────────────────────────────────────────────
def _open_stock() -> None:
    rows = st.session_state.get("fa_scan_tbl", {}).get("selection", {}).get("rows", [])
    syms = st.session_state.get("_fa_scan_syms", [])
    if rows and rows[0] < len(syms):
        st.session_state["fa_stock"] = syms[rows[0]]
        st.session_state["fa_view"] = "Stock futures"


def _scan(day: date) -> None:
    d = cached_stock_futures_scan(day)
    if d.empty:
        st.info(f"No stock futures for {day:%d %b %Y}.")
        return
    left = d.attrs["left"]
    st.markdown(f"#### Every F&O stock — front month {d.attrs['expiry']:%d %b %Y} · {_left(left)}")
    if left == 0:
        st.caption("⚠️ Expiry day: the old contract and its replacement are both counted; read builds with care.")
    cnt = d["state"].value_counts()
    with st.container(horizontal=True):
        for s in _FOUR:
            st.metric(f"{_dot(fb.lean_of(s))} {s}", int(cnt.get(s, 0)),
                      f"₹{d.loc[d['state'] == s, 'OI ₹ Cr'].sum():,.0f} Cr OI", delta_color="off", delta_arrow="off")
        st.metric("⚪ Quiet / unclear", int(len(d) - sum(int(cnt.get(s, 0)) for s in _FOUR)))
    g = d[d["state"].isin(_FOUR)].groupby(["Sector", "state"], as_index=False)["OI ₹ Cr"].sum()
    if len(g):
        with st.expander("By sector — how much open interest sits in each state"):
            g["share"] = g["OI ₹ Cr"] / g.groupby("Sector")["OI ₹ Cr"].transform("sum")
            g["rank"] = g["state"].map({s: i for i, s in enumerate(_FOUR)})
            up = g[g["state"].isin(_FOUR[:2])].groupby("Sector")["share"].sum()
            order = up.reindex(g["Sector"].unique()).fillna(0).sort_values(ascending=False).index.tolist()
            st.altair_chart(alt.Chart(g).mark_bar().encode(
                y=alt.Y("Sector:N", sort=order, title=None),
                x=alt.X("share:Q", title="share of the sector's OI whose side can be named", axis=alt.Axis(format="%")),
                color=alt.Color("state:N", title=None, scale=alt.Scale(domain=_FOUR, range=_FOUR_COL),
                                legend=alt.Legend(orient="bottom")), order=alt.Order("rank:Q"),
                tooltip=["Sector:N", "state:N", alt.Tooltip("OI ₹ Cr:Q", format=",.0f"), alt.Tooltip("share:Q", format=".0%")],
            ).properties(height=22 * len(order) + 60), width="stretch")
    a, b, c, e = st.columns([1.4, 1.4, 1.2, 1])
    sec = a.multiselect("Sector", sorted(d["Sector"].dropna().unique()), key="fa_scan_sec")
    who = b.multiselect("Who", _FOUR, key="fa_scan_who")
    sort = c.selectbox("Sort by", ["OI ₹ Cr", "OI change %", "OI 5 sessions %", "Activity ×", "Carry % a year",
                                   "Rolled %", "Day %", "Turnover ₹ Cr"], key="fa_scan_sort")
    floor = e.number_input("Minimum OI, ₹ Cr", 0, 100000, 200, 100, key="fa_scan_min")
    v = d[(d["OI ₹ Cr"] >= floor) & (d["Sector"].isin(sec) if sec else True) & (d["state"].isin(who) if who else True)]
    v = v.sort_values(sort, ascending=False, na_position="last").reset_index(drop=True)
    if v.empty:
        st.info("No stock matches these filters.")
        return
    st.session_state["_fa_scan_syms"] = v["Symbol"].tolist()
    v.insert(2, "Who", [f"{_dot(i)} {_WORD[s]}" for i, s in zip(v["lean"], v["state"])])
    v = v.drop(columns=["state", "lean"])
    f = {"Close": "%,.2f", "Day %": "%+.2f", "OI ₹ Cr": "%,.0f", "OI change %": "%+.1f", "OI 5 sessions %": "%+.1f",
         "Activity ×": "%.1f", "Carry % a year": "%+.1f", "Basis %": "%+.2f", "Rolled %": "%.0f", "Turnover ₹ Cr": "%,.0f"}
    tip = {"OI change %": "All months together, against yesterday.",
           "OI 5 sessions %": "Sum of the last five days' changes ÷ the OI before them.",
           "Activity ×": "Today's |OI change| ÷ the median of the 10 sessions before.",
           "Carry % a year": "Next month ÷ near month, per year. A dividend between the two expiries lowers it.",
           "Basis %": "Future over the official close. Since 3 Aug 2026 the close is an auction price: noisy.",
           "Rolled %": "Share of OI outside the month that expires next."}
    st.dataframe(v, hide_index=True, width="stretch", height=640, key="fa_scan_tbl", on_select=_open_stock,
                 selection_mode="single-row", placeholder="—",
                 column_config={k: st.column_config.NumberColumn(k, format=x, help=tip.get(k)) for k, x in f.items()})
    st.caption(f"{len(v)} of {len(d)} stocks. Click a row to open that stock's board.")


# ── Scores (older composite) ───────────────────────────────────────────────────────

def _render_signals_tab(fno_date: date) -> None:
    from src.dashboard.cache.queries import (
        cached_fno_composite_signals,
        cached_stock_expiry_matrix,
        cached_stock_monthly_expiries,
    )
    from src.dashboard.views.fno_stocks import (
        _ALL_SIGNALS,
        _EXP_NAMES,
        _EXP_PREFIXES,
        _render_all_stocks,
        _render_kpi_bar as _signals_kpi,
        _render_scanner,
        _render_sector_view,
    )

    st.warning(
        "**BUY / SELL here are old labels for a score that did not work.** Tested on 242 dates, Jan 2022 – Nov 2026, "
        "on the stock's own future (what can be traded), names with an ex-date nearby left out: rank against the next "
        "day −0.01 (t −1.2), the next week +0.00 (t +0.7). STRONG BUY and BUY did no better than the rest (t ≤ 0.8); "
        "STRONG SELL lagged by 0.17% next day (t −2.6), less than the cost of trading it, and not over a week. The "
        "score's strongest ingredient, the basis, looked excellent on cash closes (t 10) and vanished on the future "
        "(t −1.9): it was dividends and the two closes being struck at different moments. It mostly repeats the day's "
        "own move (rank +0.57). Kept for reference; **All stocks** is the view to use.")
    with st.expander("📖 How the score is built", expanded=False):
        st.markdown("""
**OI-Price Matrix (35%)** — the core futures signal:

| Price | OI | Signal | Meaning |
|-------|----|--------|---------|
| ↑ | ↑ | **Long Buildup** 🟢 | Fresh longs entering — strong conviction |
| ↓ | ↑ | **Short Buildup** 🔴 | Fresh shorts entering — strong conviction |
| ↑ | ↓ | **Short Cover** 🟩 | Shorts exiting — weaker bullish |
| ↓ | ↓ | **Long Unwind** 🟠 | Longs exiting — weaker bearish |

**5-Factor Score:**

| Factor | Weight | Bullish when |
|--------|--------|-------------|
| 🔄 OI Matrix | 35% | Long Buildup (OI↑ + Price↑) |
| 🏦 Cost of Carry | 20% | Annualised basis > 7% fair value |
| 📊 PCR Contrarian | 20% | PCR > 1.5 — panic puts = floor |
| 📊 Rollover | 15% | Near OI building OR forward roll with rising price |
| 🎯 Max Pain | 10% | Only material in final 7 days to expiry |
        """)

    col_oi, col_sig, col_sec = st.columns([1, 2, 2])
    with col_oi:
        min_oi_k = st.number_input(
            "Min Futures OI (K)", min_value=0, max_value=5000, value=50, step=50,
            key="fut_sig_min_oi",
        )
    min_oi = int(min_oi_k * 1000)

    expiries = cached_stock_monthly_expiries(fno_date)
    exp_labels = (
        [f"{_EXP_NAMES[i]} ({e.strftime('%d %b')})" for i, e in enumerate(expiries[:3])]
        if expiries else _EXP_NAMES[:]
    )
    sel_exp    = st.radio("Expiry", options=exp_labels, horizontal=True, key="fut_sig_exp")
    exp_idx    = exp_labels.index(sel_exp)
    exp_prefix = _EXP_PREFIXES[exp_idx]

    df_sig = cached_fno_composite_signals(fno_date, min_fut_oi=min_oi)
    if df_sig.empty:
        st.info("No F&O stock data for this date / OI filter.")
        return

    df_mat = cached_stock_expiry_matrix(fno_date, min_fut_oi=min_oi)
    if not df_mat.empty:
        mat_cols = (
            ["symbol", "spot_price", "roll_signal"]
            + [
                f"{p}_{c}"
                for p in _EXP_PREFIXES
                for c in ["fut_oi", "chg_oi", "basis_pct", "pcr", "max_pain", "mp_dist_pct"]
            ]
        )
        mat_cols = [c for c in mat_cols if c in df_mat.columns]
        df = df_sig.merge(df_mat[mat_cols], on="symbol", how="left")
    else:
        df = df_sig.copy()

    all_sectors = sorted(df["sector"].dropna().unique().tolist())
    with col_sig:
        sig_filter = st.multiselect(
            "Signal Filter", options=_ALL_SIGNALS, default=_ALL_SIGNALS, key="fut_sig_filter",
        )
    with col_sec:
        sec_filter = st.multiselect(
            "Sector Filter", options=all_sectors, default=all_sectors, key="fut_sec_filter",
        )
    if not sig_filter:
        with col_sig:
            st.caption("ℹ️ No signal selected → showing all")
    if not sec_filter:
        with col_sec:
            st.caption("ℹ️ No sector selected → showing all")

    active_sigs = sig_filter if sig_filter else _ALL_SIGNALS
    active_secs = sec_filter if sec_filter else all_sectors
    df_filtered = df[
        df["signal_label"].isin(active_sigs) & df["sector"].isin(active_secs)
    ].copy()

    _signals_kpi(df, exp_prefix)
    st.divider()

    t_sec, t_all, t_scan = st.tabs(["🏗️ By Sector", "📋 All Stocks", "🔥 Scanner"])
    with t_sec:
        _render_sector_view(df_filtered, exp_prefix)
    with t_all:
        _render_all_stocks(df_filtered, exp_prefix)
    with t_scan:
        _render_scanner(df)
