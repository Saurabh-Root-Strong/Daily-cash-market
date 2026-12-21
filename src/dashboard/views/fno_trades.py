"""
F&O Trades — the F&O stocks whose near AND next month futures stance just turned.

Landing view: a LONG list (near + next turned LONG) and a SHORT list (turned SHORT), reversals
first, plus the stocks that lost their side (went FLAT). Click a stock to open, under the lists,
the Futures Analysis month-by-month stance table, the Options Analysis expiry-by-expiry table, and
the stock's own record of turns.

Numbers come from src/analytics/fno_turns.py (the turns) and the two pages' own analytics (the
tables), so a label here is the label those pages show. Measured: a turn does not call the stock
(see fno_turns.STUDY) — the lists say what changed, never what to trade.
"""
from __future__ import annotations

from datetime import date
from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

import importlib

from src.analytics import fno_turns as ft

# The dashboard's file watcher reloads src/dashboard only: an edited src/analytics/fno_turns.py would
# stay the OLD module in a running server ("no attribute 'daily_counts'"). Re-reading it whenever this
# page module loads keeps the two in step; reload updates the module in place, so every
# `from src.analytics import fno_turns` elsewhere sees the new code too.
ft = importlib.reload(ft)
from src.analytics import futures_stance as fs
from src.dashboard.cache import turns_opt
from src.dashboard.cache.queries import (
    cached_fno_dates_available, cached_fno_latest, cached_futures_board, cached_turn_events, cached_turn_odds,
    cached_cash_close, cached_turn_counts, cached_turns, cached_turns_frame, symbol_on,
)

_PICK = "ft_pick"
_CHIP = {"long": "▲ LONG", "short": "▼ SHORT", "flat": "■ FLAT", "mixed": "◐ near≠next", "no data": "—"}
_TINT = {"▲ LONG": "background-color:#1f6f43;color:#fff", "▼ SHORT": "background-color:#7a2a2a;color:#fff",
         "■ FLAT": "background-color:#3a3f47;color:#fff", "◐ near≠next": "background-color:#5b4a1f;color:#fff"}
_SHORT_CHIP = {"long": "▲", "short": "▼", "flat": "■", "mixed": "◐", "no data": "·"}
_STRIP_TINT = {"▲": "background-color:#1f6f43;color:#fff", "▼": "background-color:#7a2a2a;color:#fff",
               "■": "background-color:#3a3f47;color:#ddd", "◐": "background-color:#5b4a1f;color:#fff"}

_FUT = "Fut (1–2d ┃ near, next ┃ pressure near · next)"
_OPT = "Opt (1–2d ┃ near, next ┃ net near · next)"
_W = {"₹ Cr/day": "small", "Price": 140, "Stock": 120, "Since": 130, _FUT: 320, _OPT: 340}
_DOT = {"long": "🟢 LONG", "short": "🔴 SHORT", "flat": "⚪ FLAT", "no data": "—",
        "bullish": "🟢 BULLISH", "bearish": "🔴 BEARISH", "balanced": "⚪ BALANCED", "quiet": "⚪ QUIET"}
_HELP = {
    "Stock": "Click any cell of a row to open the stock's futures and options tables below the lists.",
    "Turn": "The near and next month's joint label then → now. 'via' = the label in between (most turns pass "
            "through FLAT; a straight LONG → SHORT in one session happens to about one stock a day). "
            "⇄ = REVERSAL, from the opposite side, listed first. ◐ near≠next = the near and next month disagreed "
            "(one month had turned, the other not yet) — a half-way stage, not a stock split.",
    "Price": "The stock's own cash close (NSE EQ) on this session, and its change on the previous close. On a "
             "split / bonus ex-date the change is not comparable (⚠).",
    "Since": "The session the new joint label first appeared, and the sessions it has stood (today included). "
             "'new' = it appeared today, unconfirmed: 30% of new LONG / SHORT labels last one session, and 12% of "
             "changes snap back the very next session.",
    _FUT: (
        "Futures Analysis' month-by-month table in one cell. **1–2d** = its 'next 1–2 days' row: the last 5 "
        "sessions of the whole book (🟢 up = long build-up / short covering, 🔴 down = short build-up / long "
        "unwinding, ⚪ unclear = quiet; '— OI n/a' = no usual open-interest path to judge against: new to F&O, or the "
        "first ~5 sessions of a long expiry cycle (cycles run 19–25 sessions, so few past cycles were that long; up to "
        "a quarter of stocks then). Tested: it does not call the next 2 days (47–51%). **near, next** = each "
        "month's trend stance. **Pressure** = chance each month's label is still the same 10 sessions on — how "
        "LONG the label lasts, not how far price goes (— when FLAT; a fresh turn reads low):\n\n"
        "| Pressure | Still the same 10 sessions later |\n|---|---|\n| firm 80%+ | 85 in 100 |\n"
        "| holding 65–80% | 69 in 100 |\n| fading 50–65% | 56 in 100 |\n| near the flip <50% | 41 in 100 |"),
    _OPT: (
        "Options Analysis' expiry-by-expiry table in one cell. **1–2d** = the whole book's 5-session word "
        "(every contract summed). **near, next** = each month's 'Positions say'. **net** = each month's "
        "'Helping − pushing' over 5 sessions: contracts helping the price up minus those pushing it down, as a "
        "share of both (−100% = all pushing). NOT a pressure: options have no tested survival model. Tested: "
        "the words did not call the stock (51.3% vs 50.2%), and agreeing with the futures turn added nothing. "
        "⏳ = still being read (about 6 s a stock, in the background). On a past date the stock's name THAT day is "
        "read (TMPV on 16 Jun 2025 = TATAMOTORS)."),
    "Price since": "All-months futures move from the close of the session the label turned (the first close you "
                   "could have acted on), chained month to month so the roll adds nothing. 'with it' = the move "
                   "went the new label's way. A record, not evidence.",
    "₹ Cr/day": "Median futures traded value, all months, last 21 sessions.",
}


def _pct(v) -> str:
    return f"{v * 100:+.1f}%".replace("-", "−") if v is not None and np.isfinite(v) else "—"


def _press(v) -> str:
    return f"{v:.0%}" if v is not None and np.isfinite(v) else "—"


def _sess(n: int) -> str:
    return f"{n} session{'' if n == 1 else 's'}"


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
        if st.button("Try again", key="ft_retry"):
            st.rerun()


def _page(selected_date: date) -> None:
    st.subheader("🔁 F&O Trades")
    st.caption("F&O stocks whose **near and next month** futures stance just turned — the Futures Analysis "
               "trend label, read for both months together. A list of what changed, not of what to trade.")
    dates = cached_fno_dates_available()
    latest = cached_fno_latest()
    if not dates or latest is None:
        st.warning("No F&O bhavcopy loaded yet. Run `python -m src.cli backfill-fno`.")
        return
    start = next((i for i, d in enumerate(dates) if d <= selected_date), 0)
    c1, c2 = st.columns([1, 2.4], vertical_alignment="bottom")
    day = c1.selectbox("Session", dates, index=start, key=f"ft_date_{selected_date}",
                       format_func=lambda d: d.strftime("%d %b %Y (%a)"),
                       help="Follows the sidebar's date; change it here to look further back.")
    window = c2.segmented_control(
        "Turned within", list(ft.WINDOWS), default=5, key="ft_window",
        format_func=lambda w: "today" if w == 1 else f"last {w} sessions",
        help="A stock is listed when its near + next label today differs from its label this many of its own "
             "sessions back. 'today' catches only one-session changes; most turns pass through FLAT over a few "
             "sessions, so a wider window sees LONG → SHORT that took 2-3 days.") or 5
    if day > latest:
        st.info(f"The F&O file for {day:%d %b %Y} is still being read into the stance record — try again in a few "
                "minutes.")
        return
    t = cached_turns(day, int(window), latest)
    if t is None or t.empty:
        st.info(f"No stock's near + next label changed within {'today' if window == 1 else f'the last {window} sessions'}.")
        return
    _counts(t, day)
    _crowding(day, int(window), latest)
    # options are read in the background; while any is missing the lists redraw every few seconds
    _, pending = turns_opt.get(day, _build_order(_named(t, day, latest)), retry_failed=True)
    st.fragment(run_every=4 if pending else None)(_body)(day, int(window), latest, bool(pending))


def _named(t: pd.DataFrame, day: date, latest: date) -> pd.DataFrame:
    """`db_sym` = the name the bhavcopy used that day: the panel files a renamed company under its
    latest name (TMPV), the options and futures tables of 16 Jun 2025 only know TATAMOTORS."""
    t = t.assign(db_sym=[symbol_on(s, day, latest) for s in t["symbol"]])
    px = cached_cash_close(day)
    if len(px):
        t = t.assign(close=t["db_sym"].map(px["close_price"]).astype(float),
                     prev_close=t["db_sym"].map(px["prev_close"]).astype(float))
    return t


def _build_order(t: pd.DataFrame) -> list:
    """The LONG / SHORT lists first (reversals first inside them), the FLAT list last."""
    return list(t.assign(_f=t["list"].eq("flat"), _r=~t["reversal"].astype(bool)).sort_values(["_f", "_r"], kind="stable")["db_sym"])


def _body(day: date, window: int, latest: date, was_pending: bool) -> None:
    t = _named(cached_turns(day, window, latest), day, latest)
    opt, pending = turns_opt.get(day, _build_order(t))
    if was_pending and not pending:
        st.rerun()                                       # stop the timer: a full run draws without it
    if pending:
        st.caption(f"⏳ Reading options for {pending} of {len(t)} stocks in the background (about 6 s each) — "
                   "the Opt column fills in as they land.")
    odds = cached_turn_odds(day, window, latest)
    odds = odds.set_index("kind") if odds is not None and len(odds) else pd.DataFrame()
    _list(t[t["list"] == "long"], "long", odds, day, opt)
    _list(t[t["list"] == "short"], "short", odds, day, opt)
    flat = t[t["list"] == "flat"]
    with st.expander(f"■ Went FLAT — lost their side ({len(flat)})", expanded=False):
        _list(flat, "flat", odds, day, opt, title=False)
    _verdict(window)
    # inside the fragment: a click on a list reruns only this part, so the tables open here
    sym = st.session_state.get(_PICK)
    if sym and sym in set(t["symbol"]):
        _detail(day, sym, t[t["symbol"] == sym].iloc[0], window, latest)
    elif sym:
        st.caption(f"{sym} is not on these lists for {day:%d %b %Y} with this window — opening its tables anyway.")
        _detail(day, sym, None, window, latest)
    else:
        st.info("Click a stock in either list to open its futures stance table, its options table and its record "
                "of turns here.", icon=":material/touch_app:")


# ── the lists ───────────────────────────────────────────────────────────────────────────
def _counts(t: pd.DataFrame, day: date) -> None:
    lo, sh, fl = (t[t["list"] == x] for x in ("long", "short", "flat"))
    jf = cached_turns_frame(cached_fno_latest())
    today = jf[jf["trade_date"] == pd.Timestamp(day)] if jf is not None else pd.DataFrame()
    with st.container(horizontal=True):
        st.metric("Turned ▲ LONG", len(lo), f"{int(lo['reversal'].sum())} from SHORT", delta_color="off", delta_arrow="off",
                  help="Near and next both LONG now, not both LONG at the start of the window.")
        st.metric("Turned ▼ SHORT", len(sh), f"{int(sh['reversal'].sum())} from LONG", delta_color="off", delta_arrow="off",
                  help="Near and next both SHORT now, not both SHORT at the start of the window.")
        st.metric("Went ■ FLAT", len(fl), f"{int((fl['was'] == 'long').sum())} from LONG · "
                  f"{int((fl['was'] == 'short').sum())} from SHORT", delta_color="off", delta_arrow="off",
                  help="Near and next both FLAT now (the 21-session move fell inside the dead band), LONG or "
                       "SHORT at the start of the window.")
        if len(today):
            n = today["joint"].value_counts()
            st.metric("All F&O stocks now", f"{n.get('long', 0)} ▲ · {n.get('short', 0)} ▼",
                      f"{n.get('flat', 0)} flat · {n.get('mixed', 0)} near≠next", delta_color="off", delta_arrow="off",
                      help="Every F&O stock's near + next label today. 'near≠next' = the near and next month disagree: one month "
                           "has turned and the other not yet — not on the lists until both agree.")


def _crowding(day: date, window: int, latest: date) -> None:
    """Today's list sizes against the usual (median of the 250 sessions before): when far more stocks turn
    the same way than usual, the market turned and the list is mostly the market."""
    c = cached_turn_counts(latest, window)
    if c is None or c.empty or pd.Timestamp(day) not in c.index:
        return
    past = c[c.index < pd.Timestamp(day)].tail(250)
    if len(past) < 60:
        return
    now = c.loc[pd.Timestamp(day)]
    parts, crowd = [], None
    for side, word in (("long", "▲ LONG"), ("short", "▼ SHORT"), ("flat", "■ FLAT")):
        u = float(past[side].median())
        x = now[side] / u if u > 0 else np.nan
        parts.append(f"{word} {int(now[side])} (usual {u:.0f})")
        if np.isfinite(x) and x >= 2 and now[side] >= 0.12 * now["stocks"] and side != "flat":
            crowd = (word, x, now[side] / now["stocks"])
    st.caption("List sizes against the last year's usual for this window: " + " · ".join(parts) + ".")
    if crowd:
        st.warning(f"**Market-wide turn:** {crowd[2]:.0%} of F&O stocks turned {crowd[0]} — {crowd[1]:.1f}× the usual "
                   "count. On such days the list is mostly the market moving, not each stock: compare a stock with "
                   "its sector before reading anything into its own turn.", icon=":material/groups:")


def _turn_txt(r) -> str:
    s = f"{_CHIP[r['was']]} → {_CHIP[r['now']]}"
    if r["via"] is not None and isinstance(r["via"], str):
        s = f"{_CHIP[r['was']]} → {_SHORT_CHIP[r['via']]} → {_CHIP[r['now']]}"
    return s


def _fut_cell(r) -> str:
    q = r.get("q5")
    side = fs.LEAN_SIDE.get(q, 0) if isinstance(q, str) else 0
    lean = ("🟢 up" if side > 0 else "🔴 down" if side < 0 else "⚪ unclear" if q == "quiet" else
            "— OI n/a")      # no usual open-interest path yet: new to F&O, or the first sessions of a long cycle
    months = f"{_DOT.get(r['near'], '—')}, {_DOT.get(r['next'], '—')}"
    pr = " · ".join(_press(r.get(f"p_{m}", np.nan)) for m in ("near", "next"))
    return f"{lean} ┃ {months} ┃ {pr}"


def _opt_cell(sym: str, opt: pd.DataFrame) -> str:
    if sym not in opt.index:
        return "⏳ reading options…"
    o = opt.loc[sym]
    if isinstance(o.get("err"), str) and o["err"]:
        return f"— options unreadable ({str(o['err']).split(':')[0]}): reopen the page to retry"
    word = o["lean"] if isinstance(o["lean"], str) else "no data"
    lean = {"bullish": "🟢 up", "bearish": "🔴 down"}.get(word, "⚪ unclear" if word in ("balanced", "quiet") else "—")
    months = f"{_DOT.get(o['near'], '—')}, {_DOT.get(o['next'], '—')}"
    net = " · ".join(_pct0(o[f"{m}_flow"]) for m in ("near", "next"))
    return f"{lean} ┃ {months} ┃ {net}"


def _pct0(v) -> str:
    return f"{v * 100:+.0f}%".replace("-", "−") if v is not None and np.isfinite(v) else "—"


def _row(r, opt: pd.DataFrame) -> dict:
    side = r["now"] in ("long", "short")
    since = _pct(r["since"])
    if side and np.isfinite(r["since_sig"]) and int(r["held"]) > 1:
        w = r["since_sig"]
        since += " · with it" if w > 5e-4 else " · against" if w < -5e-4 else " · flat"
    elif int(r["held"]) == 1:
        since = "turned today"
    name = r["symbol"] if r["db_sym"] == r["symbol"] else f"{r['symbol']} (then {r['db_sym']})"
    return {"Stock": name + (" ⇄" if r["reversal"] else ""), "Price": _price(r), "Turn": _turn_txt(r),
            "Since": f"{pd.Timestamp(r['turned_on']):%d %b} · {_sess(int(r['held']))}"
                     + (" · new" if int(r["held"]) == 1 else ""),
            _FUT: _fut_cell(r), _OPT: _opt_cell(r["db_sym"], opt), "Price since": since,
            "₹ Cr/day": f"{r['turn_cr']:,.0f}" if np.isfinite(r["turn_cr"]) else "—"}


def _price(r) -> str:
    c, pc = r.get("close", np.nan), r.get("prev_close", np.nan)
    if not np.isfinite(c):
        return "—"
    txt = f"{c:,.2f}"
    if np.isfinite(pc) and pc > 0:
        ch = c / pc - 1
        txt += f" · {ch * 100:+.2f}%".replace("-", "−") + (" ⚠" if abs(ch) > 0.25 else "")
    return txt


def _price_tint(v: str) -> str:
    return "color:#4ade80" if "· +" in str(v) else "color:#f87171" if "· −" in str(v) else ""


def _side_tint(v: str) -> str:
    end = str(v).rsplit("→", 1)[-1]
    return "color:#4ade80" if "LONG" in end else "color:#f87171" if "SHORT" in end else ""


def _on_pick(tkey: str, syms: list) -> None:
    sel = st.session_state.get(tkey, {}).get("selection", {})
    # a click on any cell opens the stock, as does the row's tick box
    rows = list(sel.get("rows", [])) or [c[0] for c in sel.get("cells", [])]
    if rows and rows[0] < len(syms):
        st.session_state[_PICK] = syms[rows[0]]


def _list(t: pd.DataFrame, side: str, odds: pd.DataFrame, day: date, opt: pd.DataFrame, title: bool = True) -> None:
    if title:
        head = {"long": "▲ LONG list — near + next turned LONG", "short": "▼ SHORT list — near + next turned SHORT"}[side]
        st.markdown(f"**{head}** · {len(t)}")
    if t.empty:
        st.caption("None in this window.")
        return
    rows = pd.DataFrame([_row(r, opt) for _, r in t.iterrows()])
    sty = rows.style.map(lambda v: "font-weight:600" if str(v).endswith("⇄") else "", subset=["Stock"]).map(
        _side_tint, subset=["Turn"]).map(_price_tint, subset=["Price"])
    tkey = f"ft_tbl_{side}"
    syms = list(t["symbol"])
    st.dataframe(sty, hide_index=True, width="stretch", key=tkey, on_select=partial(_on_pick, tkey, syms),
                 selection_mode=["single-row", "single-cell"], height=min(38 + 35 * len(rows), 420),
                 column_config={c: st.column_config.TextColumn(c, help=h, width=_W.get(c)) for c, h in _HELP.items()})
    # what followed the same kind of turn before (outcomes known by this date)
    lines = []
    for k in sorted(t["kind"].unique(), key=lambda k: -int((t["kind"] == k).sum())):
        if k not in odds.index:
            continue
        o = odds.loc[k]
        if int(o["n"]) < ft.MIN_CASES:
            continue
        was, now = k.split("→")
        txt = (f"{_CHIP[was]} → {_CHIP[now]}: still {now.upper()} {ft.HOLD_K} sessions later "
               f"**{o['lasted'] * 100:.0f} in 100**")
        if np.isfinite(o["beat"]):
            txt += f" · beat the other stocks {o['beat'] * 100:.0f} in 100"
        lines.append(txt + f" ({int(o['n']):,} turns)")
    if lines:
        st.caption("**Same turns before** (2022 → the day before this one):  \n" + "  \n".join(lines))


def _verdict(window: int) -> None:
    S = ft.STUDY
    k = S["kinds"]
    with st.expander("Do these turns call the stock? — measured", icon=":material/info:"):
        st.caption(
            f"**No.** {S['turns']:,} turns of F&O stocks, {S['span']}, {S['window']}-session window: over the next "
            f"1, 2, 5, 10 and 21 sessions, net of the same day's average stock and counted per market day, none of "
            f"~{S['cells']} cells stood out (largest |t| {S['best_t']}, chance level). Turned LONG from SHORT: the stock "
            f"beat the others {k['short→long'][3]:.0%} of the time over 5 sessions; turned SHORT from LONG: fell behind "
            f"{k['long→short'][3]:.0%} — a coin flip either way, and the halves disagree (SHORT → LONG "
            f"{S['halves']['short→long'][0]:+.0f}bp in 2023-24, {S['halves']['short→long'][1]:+.0f}bp in 2025-26). "
            f"The options book agreeing with the turn did not help (t {S['options_agree_t']:.1f}; it agreed "
            f"{S['options_agree_share']:.0%} of the time — it repeats the price). The trend label itself earned nothing "
            f"on NSE futures 2022-26 (Futures Analysis). What IS measured: Pressure says how long a label tends to last "
            f"(AUC 0.69), and the 'same turns before' line under each list counts how often the new label held "
            f"{ft.HOLD_K} sessions. Read the lists as **where positioning changed**: a place to look, then check the "
            "tables below, the ban list and results dates (neither is in this data).")
        E = ft.EARLY
        st.caption(
            f"**Early signs of a turn — measured** ({E['stock_days']:,} stock-days with near + next LONG or SHORT, "
            "2023-26, walk-forward). The LABEL turning can be seen coming: AUC "
            + " / ".join(f"{a:.2f}" for a in E["auc_label"]) + " in 2024 / 25 / 26 — mostly the near month sitting "
            f"just past the line ({E['head_small'][0]:.0%} of those leave within 5 sessions, {E['head_small'][1]:.0%} of "
            "the rest). The PRICE turning cannot: AUC " + " / ".join(f"{a:.2f}" for a in E["auc_price"])
            + f", a coin flip every year. The label is a 21-session move, so it turns when old returns drop out of "
            f"its window — arithmetic, not news. None of {E['signs']} signs (near close to the line, near falling, far "
            "month against, all months already off, 5-day futures word against, near OI against, turnover spike, "
            f"volatility expanding) held in both halves; the closest, near OI against the trend, {E['oi_against'][0]}bp "
            f"over 5 sessions (t {E['oi_against'][1]}), split {E['oi_against'][2][0]:+.1f} / {E['oi_against'][2][1]:+.1f} "
            f"by half. Trading the label (market-netted, 0.10% a change): gross {E['trade']['hold'][0]:+.1f}%/yr, net "
            f"{E['trade']['hold'][1]:+.1f}%/yr; flattening on a warning {E['trade']['flat_on_warning']:+.1f}%, "
            f"reversing on it {E['trade']['reverse_on_warning']:+.1f}%, waiting 2 sessions to confirm "
            f"{E['trade']['confirm2']:+.1f}%. scripts/study_fno_turns_early.py")


# ── one stock ───────────────────────────────────────────────────────────────────────────
def _detail(day: date, sym: str, r, window: int, latest: date) -> None:
    st.divider()
    head = f"### {sym}"
    if r is not None:
        head += (f" — near + next turned {_CHIP[r['now']]} on {pd.Timestamp(r['turned_on']):%d %b}"
                 f" (was {_CHIP[r['was']]} {window} session{'s' if window != 1 else ''} back)")
    st.markdown(head)
    if st.button("Close", key="ft_close", icon=":material/close:"):
        st.session_state.pop(_PICK, None)
        for k in ("ft_tbl_long", "ft_tbl_short", "ft_tbl_flat"):
            st.session_state.pop(k, None)
        st.rerun()
    tab_f, tab_o, tab_h = st.tabs(["Futures — month by month", "Options — expiry by expiry", "Record of turns"])
    with tab_f:
        b = cached_futures_board(day, symbol_on(sym, day, latest))
        if not b:
            st.info("No open futures positions on this session.")
        else:
            from src.dashboard.views import futures_analysis as fa
            fa._stance(b)
    with tab_o:
        from src.dashboard.views import options_analysis as oa
        try:
            oa._expiry_table(day, symbol_on(sym, day, latest), "ft_oa_exp", "OPTSTK")
        except Exception as exc:                                       # noqa: BLE001 - futures still useful
            from src.data.connection import is_lock_error
            if is_lock_error(exc):
                raise
            st.caption(f"Options table could not be read for {sym}: {exc}")
    with tab_h:
        _history(day, sym, window, latest)


def _history(day: date, sym: str, window: int, latest: date) -> None:
    jf = cached_turns_frame(latest)
    s = ft.strip(jf, sym, day, 25)
    if s.empty:
        st.caption("No stance record for this stock.")
        return
    st.markdown(f"**Label by session — last {s.shape[1]} sessions, newest first** · ▲ LONG ▼ SHORT ■ FLAT ◐ near and next disagree")
    g = s.apply(lambda c: c.map(lambda v: _SHORT_CHIP.get(v, "·") if isinstance(v, str) else "·"))
    g.columns = [f"{pd.Timestamp(c):%d %b}" for c in g.columns]
    g.index = ["NEAR + NEXT", "all months", "near", "next"]
    st.dataframe(g.style.map(lambda v: _STRIP_TINT.get(v, "")), width="stretch")
    ev = cached_turn_events(latest, window)
    h = ft.stock_turns(jf, ev, sym, day)
    st.markdown(f"**Every turn of {sym}'s near + next label** ({window}-session window, newest first)")
    if h.empty:
        st.caption("No turn on record.")
        return
    rows = []
    for x in h.itertuples():
        side = x.now in ("long", "short")
        lasted = (f"still {x.now.upper()} · {_sess(x.lasted)}" if x.ongoing else
                  f"{_sess(x.lasted)} → {_CHIP.get(x.next_lab, '—')} after {pd.Timestamp(x.until):%d %b}")
        rows.append({"Turned on": f"{pd.Timestamp(x.trade_date):%d %b %Y}",
                     "Turn": f"{_CHIP[x.was]} → {_CHIP[x.now]}", "How long it lasted": lasted,
                     "Price while it lasted": (_pct(x.move) + (" · with it" if x.move_sig > 5e-4 else " · against"
                                                               if x.move_sig < -5e-4 else "") if side else _pct(x.move)),
                     f"Next {ft.HOLD_K} sessions vs other stocks": (
                         ("—" if not side else _pct(x.x5) + (" · beat them" if x.x5 > 0 else " · lagged"))
                         if x.x5_known else "not known yet")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A record of this stock, not a rule: the pooled test above found no edge in the turns. 'Price while "
               "it lasted' runs from the turn session's close to the close of the session the label changed "
               "(or the latest close, while it stands).")
