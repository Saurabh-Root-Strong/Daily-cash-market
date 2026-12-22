"""
Index Performance — the first page.

  1  The index future, month by month: the Futures Analysis stance table (ALL MONTHS, next 1-2 days,
     near, next, far) with its backtest date, unchanged.
  2  What the index is made of: Top 10 / Next 10 / Rest 30 (and all members, equal weight), each read
     on its NEAR and its NEXT month of stock futures with the same rule. Click a bucket: its stocks
     open right under it. The backtest date above drives this part too.
  3  Bank Nifty only: the same members by OWNER (Private banks / PSU banks), same columns, same rule.

Numbers: src/analytics/index_stance.py (buckets) and futures_stance.py (books). This file only draws.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import options_stance as osn
from src.dashboard.cache.queries import (
    cached_fno_dates_available, cached_fno_latest, cached_futures_board, cached_index_buckets,
    cached_index_buckets_then, cached_index_members, cached_index_members_then, cached_index_weights,
    cached_options_stance, cached_positions, cached_stance_board, cached_stance_panel, symbol_on,
)
from src.dashboard.views import futures_analysis as fa

_INDICES = {"NIFTY": "Nifty 50", "BANKNIFTY": "Bank Nifty", "FINNIFTY": "Fin Nifty", "MIDCPNIFTY": "Midcap Select"}
_TINT = {**fa._ST_TINT, **fa.IP_TINT}
_H10_TINT = {"✅": "background-color: rgba(38,166,91,0.30)", "❌": "background-color: rgba(229,57,53,0.30)",
             "🟡": "background-color: rgba(255,193,7,0.25)"}
_OPEN_BG = "background-color: rgba(59,130,246,0.28); font-weight: 700"
_ORDER = {"long": 0, "short": 1, "flat": 2, "no data": 3}
_ST = xs.STUDY

_BAND_TABLE = (
    "| Word | Pressure | Still the same 10 sessions later (buckets) |\n|---|---|---|\n"
    f"| firm | 80% + | {_ST['bands']['firm'][1] * 100:.0f} in 100 |\n"
    f"| holding | 65–80% | {_ST['bands']['holding'][1] * 100:.0f} in 100 |\n"
    f"| fading | 50–65% | {_ST['bands']['fading'][1] * 100:.0f} in 100 |\n"
    f"| near the flip | under 50% | {_ST['bands']['near the flip'][1] * 100:.0f} in 100 |\n\n")

_HELP = {
    "Bucket": "Nifty 50 split the way NSE ranks it: Top 10 and Next 10 = NSE's own Nifty Top 10 / Top 20 Equal "
              "Weight members (6-month average free-float cap, re-selected March and September); Rest 30 = the "
              "others. All 50 = every member at equal weight — the index future above is the cap-weighted one. "
              "Click a bucket to open its stocks under it; click it again to close.",
    "Index weight": "The bucket's share of the index: its members' NSE weights summed (equal-weight All = 100%). "
                    "The bucket's stance still averages its members EQUALLY — see Near stance.",
    "Traded value ₹ Cr/day": "The bucket's stock futures in that month, all members together: median of the last "
                             "21 sessions. The next month is thin until the roll week.",
    "Near stance": "The futures board's trend rule run on ONE series: the bucket's equal-weight average of its "
                   "members' NEAR-month returns (each contract's own closes, so a roll is never a move). 21-session "
                   "move, z-scored against its own trailing year, beyond ±0.25σ LONG / SHORT, inside FLAT. Equal "
                   "weight because NSE publishes only the top 10 weights. DESCRIPTION, NOT ADVICE: on NSE futures "
                   "2022-26 following the stance earned nothing.",
    "Near held for | pressure": None,
    "Near held for": "Sessions the bucket's near-month label has stood, and the session it appeared.",
    "Near pressure": (f"**Chance the label is still the same 10 sessions from now** — how LONG it lasts, not how "
                      f"far price goes. The futures board's model scored on the bucket's own series, tested "
                      f"walk-forward on 2023-26: AUC {_ST['auc']:.2f} on {_ST['rows']:,} bucket readings (single "
                      f"books {fs.PRESS_STUDY['auc']:.2f}); Rest 30 reads weakest ({_ST['auc_bucket']['Rest 30']:.2f}).\n\n"
                      + _BAND_TABLE + "Not a buy / sell signal."),
    "Next stance": f"The same rule on the NEXT-month contracts. Near and next carry the same label on "
                   f"{_ST['near_eq_next']:.0%} of days: a different word here is the thin next month or the calendar "
                   "spread, worth a look, not news.",
    "Next held for": "Sessions the next-month label has stood.",
    "Next pressure": "As for near, on the next-month series.",
    "Next held for | pressure": None,
    "Stocks (near)": "The members' OWN near-month stances today: ▲ LONG · ▼ SHORT · ■ FLAT (· — = no futures that "
                     "day). A bucket LONG carried by a few names shows here.",
    "Since the flip": "The bucket's near-month equal-weight move since its label appeared, signed by the side: "
                      "'working' = it went the label's way. A record, not evidence about what comes next.",
}
def _merge_help(h: dict) -> dict:
    """Held for and pressure share one column: '8 sessions · since 10 Dec | 86% · firm'."""
    h = dict(h)
    for slot in ("Near", "Next"):
        k = f"{slot} held for | pressure"
        if k in h:
            h[k] = (f"**Left of | :** {h.get(f'{slot} held for', '')}\n\n**Right of | :** "
                    f"{h.get(f'{slot} pressure', '')}\n\nNo pressure on a FLAT label: the cell shows only how long.")
            h.pop(f"{slot} held for", None)
            h.pop(f"{slot} pressure", None)
    return h


_HELP = _merge_help(_HELP)
_BUCKET_FO = (
    "**First block = the bucket's FUTURES stance** (its equal-weight series, as before). **Second = its OPTIONS**: "
    "each member's 'Positions say' net share over the last 5 sessions (helping the stock up vs pushing it down, "
    "exactly as Options Analysis reads that stock), averaged at EQUAL weight across the members, then ≥ +15% "
    f"▲ LONG, ≤ −15% ▼ SHORT, between ■ FLAT. · QUIET = under {xs.OPT_QUORUM:.0%} of the members had enough "
    "options traded to read. Open a bucket to see each stock's own pair.\n\n"
    "Green ▲ LONG, red ▼ SHORT, slate ■ FLAT, faint grey = no read. **Description, not a call:** one stock's "
    "options word was right to expiry 51.3% vs 50.2% by chance; this bucket average is not tested separately.")
for _s in ("Near", "Next"):
    _HELP[f"{_s} futures | options"] = (_BUCKET_FO + "\n\n**The futures block:** " + _HELP.pop(f"{_s} stance")
                                       if _s == "Near" else "As for near, on the next month. " + _HELP.pop(f"{_s} stance"))
_OS = xs.OWNER_STUDY
_OWN_HELP = {
    **_HELP,
    "Bucket": "Bank Nifty's members split by owner. PSU banks = the Government of India holds the majority (SBI, "
              "Bank of Baroda, Canara, PNB, Union Bank); Private banks = the rest, AU Small Finance Bank included. "
              "Same stocks as the table above, cut another way. Click a bucket to open its stocks.",
    "Index weight": "The bucket's share of Bank Nifty: its members' NSE weights summed. Private banks carry most of "
                    "the index, so the future mostly follows them. The stance still averages members EQUALLY.",
}
_OWN_HELP["Near held for | pressure"] = _HELP["Near held for | pressure"].split("**Right of | :**")[0] + (
    f"**Right of | :** **Chance the label is still the same 10 sessions from now** — how LONG it lasts, not how far "
    f"price goes. Tested walk-forward on these two buckets, 2023-26: AUC {_OS['auc']:.2f} on {_OS['rows']:,} readings, "
    "bands calibrated as below.\n\n" + _BAND_TABLE + "Not a buy / sell signal.")
_STK_HELP = {
    "Stock": "Bucket member, heaviest in the index first. Click a column title to sort by it instead.",
    "Index weight": "The stock's weight in the index at that close: NSE's own published weight (its constituents "
                    "feed, saved daily), moved by the stock's split-adjusted price to any other session — an index "
                    "weight changes only with price between NSE's quarterly free-float updates (checked: 0.007pp "
                    "average error over two months). '—' = not in the index on the weights file's date.",
    "Near future": "The near-month future's close (a back date: the close on that date).",
    "Traded value ₹ Cr/day": "This stock's near-month futures, median of the last 21 sessions.",
    "Near stance": "The Futures Analysis rule on this stock's near month (before it had futures, its "
                   "split-adjusted cash closes stand in). Description, not advice.",
    "Near held for": "Sessions the near-month label has stood; '>' = older than the record shows.",
    "Near pressure": ("**Chance the label is still the same 10 sessions from now** (the futures board's model, "
                      f"AUC {fs.PRESS_STUDY['auc']:.2f}).\n\n" + fa._ST_HELP["Pressure behind it"].split("\n\n", 1)[1]),
    "Next stance": "The same rule on the next-month contract.",
    "Next held for": "Sessions the next-month label has stood.",
    "Next pressure": "As for near, on the next month.",
    "Since the flip": "The near month's own return since the label appeared, signed by the side.",
    "Near options": "",
    "Next options": "",
    "What OI says": "Near month: price × open interest over its window, against the usual for that point of the "
                    "roll. Description only: the OI leg adds nothing to the price leg on NSE.",
}
_SK = osn.STUDY_STK
_STK_OPT_HELP = (
    "The same month's STOCK OPTIONS, exactly as Options Analysis reads them ('Positions say', same close): over the "
    "last 5 sessions, on the 17 strikes nearest the price, contracts helping the stock up (call buyers in, call "
    "writers out, put writers in, put buyers out) against those pushing it down. Net share ≥ +15% = BULLISH, ≤ −15% = "
    f"BEARISH, between = BALANCED; QUIET = under {osn.FLOW_LOTS:,} contracts or {osn.FLOW_MIN:.0%} of the book changed "
    "hands. Matched to the futures month by expiry. 'same side' / 'other side' = against this month's futures "
    "stance. '— settles today' = the contract expires this session (Options Analysis drops it too).\n\n"
    f"**Measured ({_SK['n_stocks']} liquid stocks, 2023-26):** the word was right to expiry {_SK['stance_hit'][0]:.1%} "
    f"vs {_SK['stance_hit'][1]:.1%} by chance (t {_SK['stance_hit'][2]:+.2f}), 5 sessions on {_SK['stance_hit5'][0]:.1%}. "
    "Options on the OTHER side of a futures trend did not warn of a turn (30,325 stock trend-days). It says who "
    "traded, not where the stock goes.")
_FO_HELP = (
    "**Left of | = the FUTURES stance** of this stock's month (trend rule, description). **Right of | = its OPTIONS**, "
    "'Positions say' exactly as Options Analysis reads it, in the same words: BULLISH = ▲ LONG, BEARISH = ▼ SHORT, "
    "BALANCED = ■ FLAT; · QUIET = too little traded to read.\n\n"
    "Two blocks per cell, first = futures, second = options: green ▲ LONG, red ▼ SHORT, blue ■ FLAT, grey = "
    "QUIET / no read. Two greens = both up, two reds = both down, one of each = they disagree.\n\n"
    "'— settles today' = the contract expires this session; '…' = options still being read; '— no futures' = the "
    "stock had no futures that day.\n\n**Agreement is not a signal:** on index futures, options on the same side "
    f"did not add to the move (t {xs.FO_STUDY['ret5_agree_t']:+.1f} / {xs.FO_STUDY['ret10_agree_t']:+.1f}); on stocks, "
    "options against a futures trend did not warn of a turn (30,325 stock trend-days).\n\n" + _STK_OPT_HELP)
for _s in ("Near", "Next"):
    _STK_HELP[f"{_s} futures | options"] = _FO_HELP if _s == "Near" else "As for near, on the next month."
    _STK_HELP[f"{_s} held for | pressure"] = (
        f"**Left of | :** {_STK_HELP[f'{_s} held for']}\n\n**Right of | :** {_STK_HELP[f'{_s} pressure']}\n\n"
        "No pressure on a FLAT label: only how long.")
    for _k in ("stance", "held for", "pressure", "options"):
        _STK_HELP.pop(f"{_s} {_k}", None)
_SW = {"Near futures | options": 190, "Next futures | options": 190,
       "Near held for | pressure": 300, "Next held for | pressure": 300}
_BT_HELP = {
    "Near said then": "The bucket's near-month stance and pressure after the close of the back date, from data "
                      "known then (the pressure model is fitted only on outcomes known by that date).",
    "Near · same 10 sessions later?": "What pressure forecast: same label 10 sessions on? ✅ yes · ❌ no · 🟡 same on "
                                      "the day but it changed in between. One case proves nothing: a 70% call is "
                                      "wrong 3 times in 10 by design.",
    "Near · move until it changed": "Close of the back date to the close of the session the label changed (or the "
                                    "latest date), signed by the side, equal-weight across the bucket. Gross.",
    "Near now": "The near month's label at the latest date and the move from the back date to it.",
    "Next said then": "The next-month stance and pressure on the back date.",
    "Next · same 10 sessions later?": "As for near, on the next month.",
}


def _chip(s) -> str:
    return fs.STANCE_CHIP.get(s, "—") if isinstance(s, str) else "—"


def _num(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v


def _held(stance, sessions, flip, censored) -> str:
    if not isinstance(stance, str) or stance == "no data" or not np.isfinite(_num(sessions)):
        return "—"
    n = int(sessions)
    return f"{'>' if bool(censored) else ''}{n} session{'s' if n != 1 else ''} · since {pd.Timestamp(flip):%d %b}"


def _hp(held: str, press: str) -> str:
    """'Held for | pressure' in one cell; no pressure (FLAT, no reading) -> held alone."""
    p = str(press or "").split(" · ")[0]           # the number only: the band word is in the column help
    return held if p in ("—", "") or held == "—" else f"{held} | {p}"


# futures | options in one cell as two coloured tags (MultiselectColumn): each word its own block.
# Values carry F / O so the same word on both sides stays two tags; format_func drops the letter.
_OPT_AS_FUT = {"bullish": "▲ LONG", "bearish": "▼ SHORT", "balanced": "■ FLAT", "quiet": "· QUIET", "no data": "—"}
_TAG_COLOR = {"▲ LONG": fa.UP_BRIGHT, "▼ SHORT": fa.DOWN_BRIGHT, "■ FLAT": "rgba(148,163,184,0.24)", "SEP": "rgba(255,255,255,0.01)",
              # the ticked row is tinted (primary green over the page); a tag is painted over the page, so
              # the ticked row's bar gets that tint or it sits on a dark dot
              "SEPH": "#14211c"}
_TAG_GREY = "rgba(128,128,128,0.10)"     # QUIET / not read: fainter than FLAT
_TAGS = ([f"F{w}" for w in ("▲ LONG", "▼ SHORT", "■ FLAT", "— no futures", "—")]
         + [f"O{w}" for w in ("▲ LONG", "▼ SHORT", "■ FLAT", "· QUIET", "—", "settles today", "…")] + ["SEP", "SEPH"])


def _fo_tags(fut: str, opt: str) -> list:
    """[futures tag, options tag] for one stock-month; unknown text falls back to '—'."""
    f = f"F{fut}" if f"F{fut}" in _TAGS else "F—"
    o = str(opt).replace("— settles today", "settles today")
    return [f, "SEP", f"O{o}" if f"O{o}" in _TAGS else "O—"]


# pills size to their text: pad LONG / FLAT to SHORT's width (en / thin / hair spaces, both sides so
# the word stays centred) and every | in a column lines up
_PAD = {"▲ LONG": "\u2009\u2009\u200a\u200a", "■ FLAT": "\u2002", "· QUIET": "", "—": "\u2002\u2002\u2009"}


def _tag_label(t: str) -> str:
    if t in ("SEP", "SEPH"):
        return "|"
    w = t[1:]
    p = _PAD.get(w, "")
    return f"{p}{w}{p}"


def _tag_col(label: str, help_: str):
    return st.column_config.MultiselectColumn(
        label, help=help_, width=205, options=_TAGS,
        color=[_TAG_COLOR.get(t if t in ("SEP", "SEPH") else t[1:], _TAG_GREY) for t in _TAGS],
        format_func=_tag_label)


def _press(stance, p, word) -> str:
    p = _num(p)
    if np.isfinite(p):
        return f"{p:.0%} · {word}"
    return "—" if stance in ("flat", "no data") or not isinstance(stance, str) else "— · too few readings"


def _since(stance, since, worked) -> str:
    s, w = _num(since), _num(worked)
    if stance in ("long", "short") and np.isfinite(w):
        return f"{s * 100:+.1f}% · {'working' if w > 5e-4 else 'against' if w < -5e-4 else 'flat so far'}"
    if stance == "flat" and np.isfinite(s):
        return f"{s * 100:+.1f}% · no side"
    return "—"


def _pct(v) -> str:
    v = _num(v)
    return f"{v * 100:+.1f}%" if np.isfinite(v) else "—"


def _h10(stance, held10, flip_n, flip_to, flip_date, after) -> str:
    if not isinstance(stance, str) or stance == "no data":
        return "— (no reading then)"
    if held10 is None or (isinstance(held10, float) and np.isnan(held10)):
        a = int(_num(after)) if np.isfinite(_num(after)) else 0
        return f"not known yet ({a} of 10 sessions)"
    fn = _num(flip_n)
    if bool(held10) and np.isfinite(fn) and fn <= fs.PRESS_H:
        return f"🟡 same on day 10, changed in between ({str(flip_to).upper()} {pd.Timestamp(flip_date):%d %b})"
    if bool(held10):
        return f"✅ yes — still {stance.upper()}"
    return f"❌ no — {str(flip_to).upper()} on {pd.Timestamp(flip_date):%d %b}"


def _until(stance, hold_sig, hold_ret, flip_date, d0, end) -> str:
    if not isinstance(stance, str) or stance == "no data":
        return "—"
    out = pd.Timestamp(flip_date) if pd.notna(flip_date) else pd.Timestamp(end)
    if stance == "flat":
        return f"no side · price {_pct(hold_ret)} while FLAT"
    v = _num(hold_sig)
    word = "made money" if v > 5e-4 else "lost money" if v < -5e-4 else "about flat"
    return f"{_pct(v)} · {word} ({pd.Timestamp(d0):%d %b} → {out:%d %b})" if np.isfinite(v) else "—"


# ── entry ───────────────────────────────────────────────────────────────────────────────
def render(selected_date: date) -> None:
    from src.data.connection import is_lock_error
    try:
        _page(selected_date)
    except Exception as exc:                                           # noqa: BLE001
        if not is_lock_error(exc):
            raise
        st.warning("The nightly update is writing to the database. This page works again when it finishes, "
                   "usually within a few minutes.")
        if st.button("Try again", key="ip_retry"):
            st.rerun()


def _page(selected_date: date) -> None:
    st.subheader("📊 Index Performance")
    dates = cached_fno_dates_available()
    if not dates:
        st.warning("No F&O bhavcopy loaded yet. Run `python -m src.cli backfill-fno`.")
        return
    i = next((k for k, d in enumerate(dates) if d <= selected_date), None)
    if i is None:
        st.info(f"No F&O file on or before {selected_date:%d %b %Y}: the record starts {dates[-1]:%d %b %Y}.")
        return
    day = dates[i]
    sym = st.segmented_control("Index", list(_INDICES), default="NIFTY", key="ip_index",
                               format_func=lambda s: _INDICES[s], label_visibility="collapsed") or "NIFTY"
    if day != selected_date:
        st.caption(f"⚠️ No F&O file for {selected_date:%d %b %Y} — showing {day:%d %b %Y}.")
    latest = cached_fno_latest()
    view, panel = _pick_view(sym, day, latest)
    b = cached_futures_board(view, sym)
    with st.container(border=True):
        st.markdown(f"#### {_INDICES[sym]} futures — month by month")
        fut = st.empty()
        if not b:
            st.info(f"No {_INDICES[sym]} futures on {view:%d %b %Y}.")
        else:
            with fut.container():
                fa._stance(b)                       # at once; the options column fills in below
    if latest is not None:
        with st.container(border=True):
            _buckets(sym, view, latest, back=view != day)
        if sym in xs.OWNER_SPLIT:
            with st.container(border=True):
                _buckets(sym, view, latest, back=view != day, split="owner")
    if b:
        # the options read takes seconds on a first visit: it redraws the table once the page is up
        opts, onote = _options_words(view, sym)
        with fut.container():
            fa._stance(b, opts=opts, opts_help=_OPT_HELP)
            if onote:
                st.caption(f":orange[⚠ {onote}]")
    if latest is None:
        return
    if view != day and panel is not None:
        # the page above is the back date exactly; what followed is there on request, never by default
        if st.toggle(f"Show what happened after {view:%d %b %Y}, up to {day:%d %b %Y}", value=False,
                     key="ip_show_next", help="Each row of the tables above replayed session by session: did the "
                     "label hold 10 sessions, when it changed, the move until then. Off = the page shows only what "
                     "was known on the back date."):
            with st.container(border=True):
                st.markdown(f"#### After {view:%a %d %b %Y} → {day:%a %d %b %Y}")
                said = cached_stance_board(view, sym, latest)
                if said is not None and len(said):
                    fa._next_tables(sym, pd.Timestamp(view), day, said, panel)
                _buckets_then(sym, view, day, latest)
                if sym in xs.OWNER_SPLIT:
                    _buckets_then(sym, view, day, latest, split="owner")


_BT_KEY = "ip_bt_day"

_FO = xs.FO_STUDY
_OPT_HELP = (
    "The same month's OPTIONS, from Options Analysis (its 'Positions say', the same day's close): over the last 5 "
    "sessions, contracts whose new positions help the index up against those pushing it down, net share ≥ +15% = "
    "BULLISH, ≤ −15% = BEARISH, between = BALANCED, QUIET = too little changed hands. Matched to the futures row by "
    "EXPIRY date (an options month with no future, or the reverse, shows —). ALL MONTHS = every option contract "
    "together. Next 1–2 days = Nifty's nearest weekly; the other indices list no weekly, so the whole book.\n\n"
    "'same side' / 'other side' = the options word against this row's Futures stance.\n\n"
    f"**Tested ({_FO['rows']:,} index-month-days, {_FO['from']} – {_FO['to']}, 5 indices):** on futures LONG / "
    f"SHORT days options sat on the same side {_FO['agree']:.0%} of the time and on the other side "
    f"{_FO['oppose']:.0%}. Agreement did NOT add to the futures move over the next 5 or 10 sessions (t "
    f"{_FO['ret5_agree_t']:+.1f} / {_FO['ret10_agree_t']:+.1f}, halves disagree). The label stayed 10 sessions "
    f"{_FO['held_raw'][0]:.0%} when options agreed vs {_FO['held_raw'][2]:.0%} when against — but that is the trend's "
    f"own strength, already in Pressure (after it, t {_FO['held_t']:+.1f}). On FLAT months the options side said "
    f"nothing about the next 5 sessions (t {_FO['flat_t']:+.1f}). Read it as a description, not a confirmation. "
    "scripts/study_index_fut_opt.py.")


def _options_words(day: date, sym: str) -> tuple:
    """Options' 'Positions say' per futures row key ('all', 'short', expiry Timestamp) and a note.
    Same cached contract table the Options Analysis page draws, so the two pages agree."""
    try:
        t = cached_options_stance(day, sym, "OPTIDX")
    except Exception as e:                                              # noqa: BLE001 - futures table still renders
        return {}, f"options not read for {day:%d %b %Y} ({type(e).__name__})"
    if t is None or t.empty or "stance" not in t:
        return {}, f"no index options read on {day:%d %b %Y}"
    from src.analytics.options_stance import book_read
    out = {pd.Timestamp(r["expiry"]).normalize(): r["stance"] for _, r in t.iterrows()
           if r["slot"] in ("week", "near", "next", "far")}
    out["all"] = book_read(t)["word"] if "bull5" in t else None
    wk = t[t["slot"] == "week"]
    out["short"] = wk["stance"].iloc[0] if len(wk) else out["all"]
    return out, None


def _pick_view(sym: str, day: date, latest) -> tuple:
    """The back-date picker. Returns (session the page shows, stance panel or None).

    A back date shows the WHOLE page as it read after that close: the futures table, the buckets, their
    stocks, weights and the early-turn check, from data known then. A holiday or weekend snaps to the
    session before; a date before the index had futures leaves the page on `day` with a note."""
    hi = day - timedelta(days=1)
    v = st.session_state.get(_BT_KEY)
    if v is not None and not (fa._BT_FIRST <= v <= hi):          # the sidebar date moved back past it
        st.session_state[_BT_KEY] = None
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    pick = c1.date_input("Back date", value=None, min_value=fa._BT_FIRST, max_value=hi, key=_BT_KEY,
                         format="DD/MM/YYYY",
                         help="See this page exactly as it read after that day's close — only data known then. "
                              "Clear the box to come back to the sidebar's date.")
    if pick is None:
        c2.caption(f"Pick a past date to see this page as it read after that day's close (now: {day:%d %b %Y}).")
        return day, None
    panel = cached_stance_panel(latest) if latest else None
    s = fs.session_on_or_before(panel, sym, pick) if panel is not None and len(panel) else None
    if s is None:
        c2.markdown(f":orange[⚠ {_INDICES[sym]} had no futures on or before {pick:%d %b %Y} — showing "
                    f"{day:%d %b %Y}.]")
        return day, None
    view = s.date()
    note = f" No session on {pick:%a %d %b}: the one before." if view != pick else ""
    c2.markdown(f":blue-background[📅 **As it read after the close of {view:%a %d %b %Y}**] — only data known "
                f"then.{note} Clear the date to return to {day:%d %b %Y}.")
    return view, panel


# ── part 2: the buckets, near and next month ──────────────────────────────────────────────
def _keys(prefix: str, name: str | None) -> list:
    """Widget keys for this layout: a new layout gets new keys, so no stale tick carries over."""
    if name is None:
        return [(f"{prefix}_all", 0)]
    return [(f"{prefix}_{name}_top", 0), (f"{prefix}_{name}_bot", None)]


def _resolve(names: list, state: str, prefix: str) -> str | None:
    """The bucket to open, read before drawing (a click's tick is in state at the start of its rerun)."""
    cur = st.session_state.get(state)
    cur = cur if cur in names else None
    k = names.index(cur) + 1 if cur else 0
    for key, off in _keys(prefix, cur):
        stt = st.session_state.get(key)
        if stt is None:                       # not drawn yet in this layout
            continue
        rows = list(((stt.get("selection") or {}).get("rows")) or [])
        if cur is not None and off == 0:      # the top piece carries the open row's tick (selection_default)
            if not rows:                      # tick removed -> close
                cur = None
                break
            if rows[0] == k - 1:              # still ticked: nothing new
                continue
        elif not rows:
            continue
        j = rows[0] + (k if off is None else off)
        if j < len(names):
            cur = None if names[j] == cur else names[j]
            break
    st.session_state[state] = cur
    return cur


_W = {"Bucket": 150, "Index weight": 95, "Traded value ₹ Cr/day": 120, "Near stance": 95, "Near held for": 160, "Near pressure": 140,
      "Next stance": 95, "Next held for": 160, "Next pressure": 140,
      "Near held for | pressure": 280, "Next held for | pressure": 280, "Stocks (near)": 140, "Since the flip": 140,
      "Near said then": 150, "Near · same 10 sessions later?": 200, "Near · move until it changed": 230,
      "Near now": 120, "Next said then": 150, "Next · same 10 sessions later?": 200}


def _draw(rows: pd.DataFrame, helps: dict, key: str, opened: str | None = None, tick: int | None = None):
    sty = rows.style.map(lambda v: _TINT.get(v, ""), subset=[c for c in rows if c.endswith("stance")])
    h10 = [c for c in rows if "same 10" in c]
    if h10:
        sty = sty.map(lambda v: _H10_TINT.get(str(v)[:1], ""), subset=h10)
    said = [c for c in rows if c.endswith("said then")]
    if said:
        sty = sty.map(lambda v: _TINT.get(str(v).split(" · ")[0], ""), subset=said)
    if opened:
        sty = sty.map(lambda v: _OPEN_BG if v == opened else "", subset=[rows.columns[0]])
    return st.dataframe(sty, hide_index=True, width="stretch", height=38 + 35 * len(rows),
                        on_select="rerun", selection_mode="single-row", key=key,
                        selection_default={"selection": {"rows": [tick]}} if tick is not None else None,
                        column_config={c: (_tag_col(c, h) if c.endswith("futures | options")
                                           else st.column_config.TextColumn(c, help=h, width=_W.get(c)))
                                       for c, h in helps.items()})


def _split(rows: pd.DataFrame, names: list, pick: str | None, prefix: str, helps: dict, under) -> None:
    rows = rows.copy()
    col = rows.columns[0]
    rows[col] = [("▾ " if n == pick else "▸ ") + v for n, v in zip(names, rows[col])]
    if pick is None:
        _draw(rows, helps, _keys(prefix, None)[0][0])
        return
    k = names.index(pick) + 1
    (top, _), (bot, _) = _keys(prefix, pick)
    _draw(rows.iloc[:k], helps, top, opened=rows[col].iloc[k - 1], tick=k - 1)
    under(pick)
    if k < len(rows):
        _draw(rows.iloc[k:], helps, bot)


def _wide(t: pd.DataFrame) -> pd.DataFrame:
    """bucket x slot rows -> one row per bucket, near_* and next_* columns, in the basket's order."""
    order = list(dict.fromkeys(t["bucket"]))
    w = None
    for slot in xs.SLOTS:
        x = t[t["slot"] == slot].drop(columns="slot").set_index("bucket").add_prefix(f"{slot}_")
        w = x if w is None else w.join(x, how="outer")
    return w.reindex(order).reset_index()


def _expiry_line(t: pd.DataFrame) -> str:
    out = []
    for slot in xs.SLOTS:
        x = t[(t["slot"] == slot) & t["expiry"].notna()]
        if len(x):
            e, left = pd.Timestamp(x["expiry"].iloc[0]), int(x["left"].iloc[0])
            out.append(f"**{slot}** = {e:%d %b} contract ({fa._left(left)})")
    return " · ".join(out)


def _owner_read(sym: str, day: date, t: pd.DataFrame) -> None:
    """Owner table: one line when Private and PSU sit on opposite sides, and its how-to-read box."""
    near = dict(zip(t.loc[t["slot"] == "near", "bucket"], t.loc[t["slot"] == "near", "stance"]))
    pv, ps = near.get(xs.PVT), near.get(xs.PSU)
    w = _OS["split_with"]
    if {pv, ps} == {"long", "short"}:
        st.markdown(f"**Private {fs.STANCE_CHIP[pv]} · PSU {fs.STANCE_CHIP[ps]} — opposite sides.** Seen on "
                    f"{_OS['split']:.0%} of sessions since 2022; the Bank Nifty future then read with Private {w[0] * 100:.0f} "
                    f"in 100, with PSU {w[1] * 100:.0f}, FLAT {w[2] * 100:.0f}. What came next: nothing measurable.")
    unk = xs.owner_unknown(day, sym)
    if unk:
        st.markdown(f":orange[⚠ owner not on record for {', '.join(unk)}: counted as private — check]")
    with st.expander("How to read this table", icon=":material/info:"):
        st.caption(
            "**Description of who is carrying Bank Nifty, not a call.** The same members as the table above, split "
            "by owner; same rule (21-session equal-weight move, z against its own year), near and next month. "
            f"Since 2022 Private banks carried the future's label {_OS['pvt_same']:.0%} of days (opposite "
            f"{_OS['pvt_opp']:.1%}), PSU banks {_OS['psu_same']:.0%} (opposite {_OS['psu_opp']:.1%}): the future "
            f"mostly follows the private side, which is most of its weight. Pressure works on these buckets as on "
            f"the others (AUC {_OS['auc']:.2f}). **Tested and found nothing:** PSU off the future's side, Private off "
            f"it, or the two on opposite sides did not change how long the future's label lasted or where it went "
            f"next ({_OS['tests']} tests, best t {_OS['best_t']:+.1f}, bar 3). Click a bucket to open its stocks. "
            "scripts/study_bank_owner_split.py.")


def _bucket_notes(t: pd.DataFrame, day: date, sym: str, split: str = "size") -> list:
    notes = []
    if pd.Timestamp(day).date() < xs.BASE_FROM:
        notes.append(f"basket = NSE's Mar-2026 selection applied backwards: on {day:%d %b %Y} the index held other "
                     "names in places, so read this as 'today's leaders then', not the index's own split")
    short = t[(t["slot"] == "near") & (t["n_today"] < t["members"])]
    for r in short.itertuples():
        if r.bucket.startswith("All"):
            continue
        notes.append(f"{r.bucket}: {r.members - r.n_today} of {r.members} had no usable futures return that day "
                     "(not in F&O yet, or an ex-date) — the average is over the rest")
    if (t["stance"] == "no data").any():
        notes.append(f"no bucket stance yet: the rule needs about {fs.WARMUP} sessions of "
                     "futures history and the F&O record starts 03 Jan 2022")
    near = t[t["slot"] == "near"]
    if len(near) and int(near["left"].iloc[0]) == 0:
        notes.append("the near month settles today: from the next session 'near' is the current next month")
    w = _wide(t)
    diff = [r.bucket for r in w.itertuples() if isinstance(r.near_stance, str) and isinstance(r.next_stance, str)
            and r.near_stance != r.next_stance and "no data" not in (r.near_stance, r.next_stance)]
    if diff:
        notes.append(f"near and next read differently for {', '.join(diff)} (they agree on "
                     f"{_ST['near_eq_next']:.0%} of days): the thin next month or the calendar spread")
    if sym != "NIFTY" and split == "size":
        notes.append("buckets cut on the widest gaps in NSE's published weights; the pressure check was run on "
                     "Nifty's buckets")
    return notes


def _ids(sym: str, split: str) -> tuple:
    """(open-bucket state key, widget-key prefix stem) for one table: the size and owner tables of one
    index never share a tick or an open row."""
    tag = "" if split == "size" else "o"
    return f"ip_open_{sym}{tag}", f"ip_b{tag}_{sym}"


def _buckets(sym: str, day: date, latest: date, back: bool = False, split: str = "size") -> None:
    name = _INDICES[sym]
    own = split == "owner"
    t = cached_index_buckets(day, latest, sym, split)
    meta = xs.basket(day, sym, split)
    labels = " · ".join(k for k in (meta.get("buckets") or {}) if not k.startswith("All"))
    st.markdown(f"#### {name} by owner — {labels}" if own else f"#### What {name} is made of — {labels}")
    if t is None or t.empty:
        st.caption("No bucket rows for this session: the newest F&O file is still being read into the table — "
                   "try again in a few minutes." if day > latest else "No stock futures rows for this session.")
        return
    st.caption(f"After the close of {day:%d %b %Y} · {_expiry_line(t)}")
    w = _wide(t)
    names = list(w["bucket"])
    rows = pd.DataFrame([_bucket_cells(r) for r in w.itertuples()])
    rows.insert(1, "Index weight", _bucket_weights(sym, day, names, meta))
    with st.spinner("Reading the members' options…"):
        pos = _basket_opts(sym, day, latest)
    for slot in ("near", "next"):
        fut = f"{slot.capitalize()} stance"
        exp = t.loc[t["slot"] == slot, "expiry"]
        exp = exp.iloc[0] if len(exp) else None
        words = [_bucket_opt_label(pos, (meta.get("buckets") or {}).get(n, ()), exp) for n in names]
        rows[fut] = [_fo_tags(c, w) for c, w in zip(rows[fut], words)]
        rows = rows.rename(columns={fut: f"{slot.capitalize()} futures | options"})
    if pos.get("_err"):
        st.caption(f":orange[⚠ options not read ({pos['_err']}): the futures blocks stand]")
    state, stem = _ids(sym, split)
    pick = _resolve(names, state, f"{stem}_{day:%Y%m%d}")
    if pick in names:                                   # the ticked row: its bar on the row's own tint
        i = names.index(pick)
        for c in [c for c in rows if c.endswith("futures | options")]:
            rows.at[i, c] = ["SEPH" if x == "SEP" else x for x in rows.at[i, c]]
    _split(rows, names, pick, f"{stem}_{day:%Y%m%d}", _OWN_HELP if own else _HELP,
           lambda b: _members(sym, b, day, latest, state))
    notes = _bucket_notes(t, day, sym, split)
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))
    if own:
        _owner_read(sym, day, t)
        return
    _early_turn(sym, day, latest, t, back)
    with st.expander("How to read this table", icon=":material/info:"):
        st.caption("**Description of the buckets, not a call.** Stock futures are monthly, so each bucket is read on "
                   "its near and its next month. Same rule as the index table above, run on each bucket's equal-weight "
                   "average of its members' month returns. On NSE futures 2022-26 following the stance earned nothing; "
                   "pressure is the one measured column — how LONG the label tends to last (buckets AUC "
                   f"{_ST['auc']:.2f}), not how far price goes. Top 10 near matched the {name} future's label "
                   f"{_ST['top10_vs_nifty'][0]:.0%} of days and opposed it {_ST['top10_vs_nifty'][1]:.1%} (Nifty). "
                   f"Basket: {meta.get('source', '')}. Click a bucket to open its stocks; hover a column title for "
                   "its definition.")


def _early_turn(sym: str, day: date, latest: date, t: pd.DataFrame, back: bool = False) -> None:
    """One box: is the index label showing early signs of a turn, with what that meant in 2022-26."""
    from src.dashboard.cache.queries import cached_stance_board
    ib = cached_stance_board(day, sym, latest)
    if ib is None or ib.empty or not (ib["slot"] == "all").any():
        return
    r = ib[ib["slot"] == "all"].iloc[0]
    stn, p = r["stance"], _num(r["pressure"])
    if stn not in ("long", "short") or not np.isfinite(p):
        return
    E = xs.EARLY_STUDY
    rates = E["NIFTY" if sym == "NIFTY" else "pooled"]
    word = fs.press_word(p)
    chg, opp = rates[word]
    near = t[t["slot"] == "near"]
    off = [b for b, x in zip(near["bucket"], near["stance"]) if x in ("long", "short", "flat") and x != stn]
    side, other = stn.upper(), "SHORT" if stn == "long" else "LONG"
    name = _INDICES[sym]
    lines = [f"**{name} future {fs.STANCE_CHIP[stn]}, pressure {p:.0%} ({word}).** In 2022-26, index labels at this "
             f"pressure had changed 10 sessions later **{chg * 100:.0f} in 100** times"
             f"{' (Nifty)' if sym == 'NIFTY' else ' (4 indices)'}; {other} itself showed up within 10 sessions "
             f"{opp * 100:.0f} in 100."]
    if off:
        lines.append(f"Off the {side} side already: **{', '.join(off)}**. With a bucket or the equal-weight basket "
                     f"off-side, the {other} side appeared within 10 sessions more often (+{E['opp_add'][0] * 100:.0f} "
                     f"to +{E['opp_add'][1] * 100:.0f} pts, pressure held equal) — weaker in 2025-26, not significant "
                     "on Nifty alone, so a lean, not a finding.")
    else:
        lines.append(f"Every bucket is still on the {side} side.")
    fl = E["flat_then"]
    lines.append(f"After a {side} turns FLAT, the next label was {side} again {fl['back'] * 100:.0f} in 100 and {other} "
                 f"{fl['other'] * 100:.0f} in 100. **Price after a turn: nothing measurable** (next 10 sessions "
                 f"{E['after_exit_10'][0]:+.2f}% against the old side, t {E['after_exit_10'][1]:+.1f}) — a warning about "
                 "the LABEL, not a sell / buy.")
    hot = word in ("near the flip", "fading")
    head = (f"{'🟠' if hot else '🟢'} Early-turn check — {name} {side} · pressure {p:.0%} ({word}) · changed within "
            f"10 sessions {chg * 100:.0f} in 100 before" + (f" · off-side: {', '.join(off)}" if off else ""))
    with st.expander(head):
        st.markdown(" ".join(lines))
        st.caption("Tested on 3,185 index-days: pressure IS the early warning (AUC 0.70); bucket disagreement, members' "
                   "breadth and the next month add nothing to whether the label changes, only a little to which way. "
                   "scripts/study_index_early_turn.py."
                   + (" On a back date these rates come from the whole 2022-26 record, including sessions after "
                      "it — the reading itself (stance, pressure, buckets) uses only data known then." if back else ""))


def _bucket_weights(sym: str, day: date, names: list, meta: dict) -> list:
    """Each bucket's share of the index (its members' weights summed), as text: '55.1%'."""
    allm = tuple(dict.fromkeys(s for v in (meta.get("buckets") or {}).values() for s in v))
    w, _ = cached_index_weights(day, sym, allm)
    out = []
    for n in names:
        mem = (meta.get("buckets") or {}).get(n, ())
        got = [w[s] for s in mem if s in w]
        out.append(f"{sum(got):.1f}%" + ("" if len(got) == len(mem) else f" ({len(got)}/{len(mem)})") if got else "—")
    return out


def _bucket_cells(r) -> dict:
    n = int(r.near_members) if np.isfinite(_num(getattr(r, "near_members", np.nan))) else 0
    tv = _num(getattr(r, "near_turn_cr", np.nan))
    cnt = (f"▲{int(r.near_n_long)} ▼{int(r.near_n_short)} ■{int(r.near_n_flat)}"
           + (f" —{int(r.near_n_none)}" if _num(r.near_n_none) > 0 else "")) if np.isfinite(_num(r.near_n_long)) else "—"
    return {"Bucket": f"{r.bucket} · {n} stocks" if not r.bucket.startswith("All") else f"{r.bucket} · equal weight",
            "Traded value ₹ Cr/day": f"₹{tv:,.0f} Cr" if np.isfinite(tv) else "—",
            "Near stance": _chip(r.near_stance),
            "Near held for | pressure": _hp(_held(r.near_stance, r.near_sessions, r.near_flip, r.near_censored),
                                            _press(r.near_stance, r.near_pressure, r.near_press_word)),
            "Next stance": _chip(getattr(r, "next_stance", None)),
            "Next held for | pressure": _hp(_held(getattr(r, "next_stance", None), getattr(r, "next_sessions", np.nan),
                                                  getattr(r, "next_flip", None), getattr(r, "next_censored", False)),
                                            _press(getattr(r, "next_stance", None), getattr(r, "next_pressure", np.nan),
                                                   getattr(r, "next_press_word", "—"))),
            "Stocks (near)": cnt,
            "Since the flip": _since(r.near_stance, r.near_since, r.near_worked)}


_WFMT = {"Index weight": lambda v: f"{v:.2f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"}


def _weighted(m: pd.DataFrame, sym: str, day: date) -> tuple:
    """Members heaviest first (no weight -> last, in stance order), plus the weight source line."""
    w, info = cached_index_weights(day, sym, tuple(m["symbol"]))
    m = _sorted(m).assign(wt=lambda x: x["symbol"].map(w).astype(float))
    m = m.assign(_k=m["wt"].isna()).sort_values(["_k", "wt"], ascending=[True, False], kind="stable")
    return m.drop(columns="_k"), _wsource(info, day)


def _wsource(info: dict, day) -> str:
    if not info or info.get("source") is None:
        return "no NSE weights file found: stance order instead"
    asof = pd.Timestamp(info["asof"])
    if info.get("drift", 0) == 0:
        txt = f"weights: NSE, {asof:%d %b %Y} close"
    elif info.get("exact"):
        txt = f"weights: NSE's {asof:%d %b} close moved by price to {pd.Timestamp(day):%d %b}"
    else:
        txt = (f"weights ≈ NSE's {asof:%d %b %Y} file moved {'back ' if info.get('backwards') else ''}by price "
               f"{info['drift']} sessions — an estimate (free-float updates in between are not known)")
    if info.get("missing"):
        txt += f" · no weight (not in the index on that file): {', '.join(info['missing'])}"
    return txt


def _sorted(m: pd.DataFrame, col: str = "near_stance", pcol: str = "near_pressure") -> pd.DataFrame:
    if col not in m:
        return m
    o = m[col].map(lambda s: _ORDER.get(s, 4) if isinstance(s, str) else 4)
    p = pd.to_numeric(m.get(pcol), errors="coerce").fillna(-1)
    return m.assign(_o=o, _p=-p).sort_values(["_o", "_p"], kind="stable").drop(columns=["_o", "_p"])


def _g(r, c, default=np.nan):
    v = getattr(r, c, default)
    return default if v is None else v


def _opt_word(opts: dict | None, sym: str, exp, fut_cell: str) -> str:
    """One stock-month's options cell: the word and its side against the futures cell."""
    if opts is None:
        return "…"
    if exp is None or pd.isna(exp):
        return "—"
    e = pd.Timestamp(exp).date()
    got = opts.get((sym, e))
    if got:
        return _OPT_AS_FUT.get(got["stance"], "—")
    return "— settles today" if e <= opts.get("_day", e) else "—"


def _basket_opts(sym: str, day: date, latest: date) -> dict:
    """Positions say for EVERY member of the index, near and next month: one batched read, cached, shared by
    the bucket rows, the owner rows and every stock table (same request -> same cache entry)."""
    t = cached_index_buckets(day, latest, sym)
    if t is None or t.empty:
        return {"_day": day}
    es = tuple(sorted({pd.Timestamp(x).date() for x in t["expiry"] if pd.notna(x)}))
    allm = sorted({s for v in (xs.basket(day, sym).get("buckets") or {}).values() for s in v})
    # the options files use the name in force THAT day (TATAMOTORS / ZOMATO before the renames), the panel the
    # latest (TMPV / ETERNAL): ask under the day's name, file the answer back under the member's name
    on = {s: symbol_on(s, day, latest) for s in allm}
    want = tuple((on[s], es) for s in allm) if es else ()
    try:
        out = dict(cached_positions(day, tuple(want))) if want else {}
    except Exception as e:                                              # noqa: BLE001 - futures columns still stand
        return {"_day": day, "_err": type(e).__name__}
    for s, o in on.items():
        if o != s:
            for e in es:
                if (o, e) in out:
                    out[(s, e)] = out.pop((o, e))
    out["_day"] = day
    return out


def _bucket_opt_label(pos: dict, mem: tuple, exp) -> str:
    """A bucket-month's options in the futures' words, from its members' reads (xs.bucket_options)."""
    if exp is None or pd.isna(exp):
        return "—"
    e = pd.Timestamp(exp).date()
    if e <= pos.get("_day", e):
        return "— settles today"
    if pos.get("_err"):
        return "—"
    return _OPT_AS_FUT.get(xs.bucket_options(pos, tuple(mem), e)["word"], "—")


def _stock_cells(r) -> dict:
    px, tv = _num(_g(r, "near_px")), _num(_g(r, "near_turn_cr"))
    oi = _g(r, "near_oi_label", "—")
    return {"Stock": r.symbol,
            "Near future": f"₹{px:,.2f}" if np.isfinite(px) else "—",
            "Traded value ₹ Cr/day": f"₹{tv:,.0f} Cr" if np.isfinite(tv) else "—",
            "Near stance": _chip(_g(r, "near_stance", None)) if isinstance(_g(r, "near_stance", None), str) else "— no futures",
            "Near held for | pressure": _hp(_held(_g(r, "near_stance", None), _g(r, "near_sessions"),
                                                  _g(r, "near_flip", None), _g(r, "near_censored", False)),
                                            _press(_g(r, "near_stance", None), _g(r, "near_pressure"),
                                                   _g(r, "near_press_word", "—"))),
            "Next stance": _chip(_g(r, "next_stance", None)),
            "Next held for | pressure": _hp(_held(_g(r, "next_stance", None), _g(r, "next_sessions"),
                                                  _g(r, "next_flip", None), _g(r, "next_censored", False)),
                                            _press(_g(r, "next_stance", None), _g(r, "next_pressure"),
                                                   _g(r, "next_press_word", "—"))),
            "Since the flip": _since(_g(r, "near_stance", None), _g(r, "near_since"), _g(r, "near_worked")),
            "What OI says": oi if isinstance(oi, str) else "—"}


def _stock_table(m: pd.DataFrame, opts: dict | None) -> None:
    rows = pd.DataFrame([_stock_cells(r) for r in m.itertuples()])
    rows.insert(1, "Index weight", m["wt"].to_numpy())
    for slot in ("near", "next"):
        fut = f"{slot.capitalize()} stance"
        rows[fut] = [_fo_tags(c, _opt_word(opts, r.symbol, _g(r, f'{slot}_expiry', None), c))
                     for r, c in zip(m.itertuples(), rows[fut])]
        rows = rows.rename(columns={fut: f"{slot.capitalize()} futures | options"})
    sty = rows.style.map(lambda v: fa._OI_TINT.get(str(v), ""), subset=["What OI says"]).format(_WFMT)
    cfg = {}
    for c, h in _STK_HELP.items():
        if c == "Index weight":
            cfg[c] = st.column_config.Column(c, help=h)
        elif c.endswith("futures | options"):
            cfg[c] = _tag_col(c, h)
        else:
            cfg[c] = st.column_config.TextColumn(c, help=h, width=_SW.get(c))
    st.dataframe(sty, hide_index=True, width="stretch", height=38 + 35 * len(rows), column_config=cfg)


def _members(sym: str, bucket: str, day: date, latest: date, state: str | None = None) -> None:
    m = cached_index_members(day, latest, bucket, sym)
    with st.container(border=True):
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        c1.markdown(f"**{bucket} — stocks**, near and next month · {day:%d %b %Y}")
        if c2.button("Close", key=f"ip_close_{sym}_{bucket}", icon=":material/close:", width="stretch"):
            st.session_state[state or f"ip_open_{sym}"] = None
            st.rerun()
        if m is None or m.empty:
            st.caption("No member rows for this session.")
            return
        m, src = _weighted(m, sym, day)
        tbl = st.empty()
        with tbl.container():
            _stock_table(m, None)                     # at once; the options columns fill in below
        st.caption(src[:1].upper() + src[1:] + ".")
        opts = _basket_opts(sym, day, latest)
        with tbl.container():
            _stock_table(m, opts)
        if opts.get("_err"):
            st.caption(f":orange[⚠ options not read ({opts['_err']}): the futures columns stand]")
        cash = [r.symbol for r in m.itertuples() if _num(_g(r, "all_cash_n", 0)) > 0
                and isinstance(_g(r, "near_stance", None), str)]
        if cash:
            st.caption(f":orange[⚠ partly read on cash closes (new to F&O inside the 272-session window): "
                       f"{', '.join(cash)}]")


# ── back date: the bucket table as it read then, and what followed ─────────────────────────
def _buckets_then(sym: str, d0: date, d1: date, latest: date, split: str = "size") -> None:
    panel = cached_stance_panel(latest)
    s = fs.session_on_or_before(panel, sym, d0) if panel is not None and len(panel) else None
    if s is None:
        return
    d0 = s.date()
    t = cached_index_buckets_then(d0, d1, latest, sym, split)
    what = "by owner" if split == "owner" else "buckets"
    st.markdown(f"#### Backtest · {what} on {d0:%a %d %b %Y} → {d1:%a %d %b %Y}")
    if t is None or t.empty:
        st.caption(f"No bucket rows on {d0:%d %b %Y}.")
        return
    st.caption(f"{_expiry_line(t)} on the back date")
    w = _wide(t)
    names = list(w["bucket"])
    rows = pd.DataFrame([_then_cells(r, d0, d1) for r in w.itertuples()])
    tag = "" if split == "size" else "o"
    prefix = f"ip_bt{tag}_{sym}_{d0:%Y%m%d}_{d1:%Y%m%d}"
    state = f"ip_bt_open_{sym}{tag}"
    pick = _resolve(names, state, prefix)
    helps = {"Bucket": (_OWN_HELP if tag else _HELP)["Bucket"], **_BT_HELP,
             "Stocks (near)": "Members' own near-month stances on the back date."}
    _split(rows, names, pick, prefix, helps, lambda b: _members_then(sym, b, d0, d1, latest, state))
    notes = _bucket_notes(t, d0, sym, split)
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in dict.fromkeys(notes)))
    with st.expander("How to read the backtest", icon=":material/info:"):
        st.caption(f"What the bucket table said after the close of {d0:%d %b %Y} (that day's basket, data known then) "
                   f"and what each month did up to {d1:%d %b %Y}. A month row rolls into the next contract at expiry, "
                   "as a trader rolling it would. Close-to-close, gross of costs, equal weight across the bucket. "
                   "**One date is one example, not proof.**")


def _then_cells(r, d0, d1) -> dict:
    def said(slot):
        stn = _g(r, f"{slot}_stance", None)
        out = _chip(stn)
        p = _num(_g(r, f"{slot}_pressure"))
        return out + (f" · {p:.0%} {_g(r, f'{slot}_press_word', '')}" if np.isfinite(p) else "")
    near = _g(r, "near_stance", None)
    cnt = (f"▲{int(r.near_n_long)} ▼{int(r.near_n_short)} ■{int(r.near_n_flat)}"
           if np.isfinite(_num(_g(r, "near_n_long"))) else "—")
    return {"Bucket": r.bucket,
            "Near said then": said("near"),
            "Near · same 10 sessions later?": _h10(near, _g(r, "near_held10", None), _g(r, "near_flip_n"),
                                                   _g(r, "near_flip_to", None), _g(r, "near_flip_date", None),
                                                   _g(r, "near_after", 0)),
            "Near · move until it changed": _until(near, _g(r, "near_hold_sig"), _g(r, "near_hold_ret"),
                                                   _g(r, "near_flip_date", None), d0, d1),
            "Near now": f"{_chip(_g(r, 'near_st_end', None))} · {_pct(_g(r, 'near_r_end'))}",
            "Next said then": said("next"),
            "Next · same 10 sessions later?": _h10(_g(r, "next_stance", None), _g(r, "next_held10", None),
                                                   _g(r, "next_flip_n"), _g(r, "next_flip_to", None),
                                                   _g(r, "next_flip_date", None), _g(r, "next_after", 0)),
            "Stocks (near)": cnt}


def _members_then(sym: str, bucket: str, d0: date, d1: date, latest: date, state: str | None = None) -> None:
    m = cached_index_members_then(d0, d1, latest, bucket, sym)
    with st.container(border=True):
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        c1.markdown(f"**{bucket} — stocks on {d0:%d %b %Y}** (that day's basket) → {d1:%d %b %Y}")
        if c2.button("Close", key=f"ip_bt_close_{sym}_{bucket}", icon=":material/close:", width="stretch"):
            st.session_state[state or f"ip_bt_open_{sym}"] = None
            st.rerun()
        if m is None or m.empty or "near_stance" not in m:
            st.caption("No member futures rows on that date.")
            return
        m, src = _weighted(m, sym, d0)
        out = []
        for r in m.itertuples():
            near = _g(r, "near_stance", None)
            px = _num(_g(r, "near_px"))
            stp = _num(_g(r, "near_pressure"))
            out.append({
                "Stock": r.symbol, "Index weight": _num(r.wt),
                f"Near future on {d0:%d %b}": f"₹{px:,.2f}" if np.isfinite(px) else "—",
                "Near said then": (_chip(near) + (f" · {stp:.0%} {_g(r, 'near_press_word', '')}" if np.isfinite(stp) else ""))
                if isinstance(near, str) else "— no futures",
                "Near · same 10 sessions later?": _h10(near, _g(r, "near_held10", None), _g(r, "near_flip_n"),
                                                       _g(r, "near_flip_to", None), _g(r, "near_flip_date", None),
                                                       _g(r, "near_after", 0)),
                "Near · move until it changed": _until(near, _g(r, "near_hold_sig"), _g(r, "near_hold_ret"),
                                                       _g(r, "near_flip_date", None), d0, d1),
                "Near now": f"{_chip(_g(r, 'near_st_end', None))} · {_pct(_g(r, 'near_r_end'))}",
                "Next said then": _chip(_g(r, "next_stance", None)),
                "Next · same 10 sessions later?": _h10(_g(r, "next_stance", None), _g(r, "next_held10", None),
                                                       _g(r, "next_flip_n"), _g(r, "next_flip_to", None),
                                                       _g(r, "next_flip_date", None), _g(r, "next_after", 0)),
            })
        rows = pd.DataFrame(out)
        sty = rows.style.map(lambda v: _TINT.get(str(v).split(" · ")[0], ""),
                             subset=["Near said then", "Next said then"]).map(
            lambda v: _H10_TINT.get(str(v)[:1], ""), subset=["Near · same 10 sessions later?",
                                                            "Next · same 10 sessions later?"]).format(_WFMT)
        st.dataframe(sty, hide_index=True, width="stretch", height=38 + 35 * len(rows),
                     column_config={**{c: st.column_config.TextColumn(c, help=h) for c, h in _BT_HELP.items()},
                                    "Index weight": st.column_config.Column("Index weight", help=_STK_HELP["Index weight"])})
        st.caption(src[:1].upper() + src[1:] + ". Each stock's month follows its slot through a roll, close over close, never across two "
                   "contracts. Gross of costs.")
