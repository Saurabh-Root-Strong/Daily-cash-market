"""
Options Analysis — who did what at every strike, one column per session.

Laid out like Equity_Intra_BTST's Index F&O Management page (buckets, CALLS / PUTS grids, tug
of war, unusual moves, per-strike panels), from the official end-of-day bhavcopy.

  Index options  one index, one expiry
  Stock options  the same page for one F&O stock
  All stocks     every F&O stock on one row; click one to open it
  Expiries       every expiry of an index, and the stock futures roll matrix

All numbers come from src/analytics/options_board.py; this file only draws.
"""
from __future__ import annotations

from datetime import date
from functools import partial

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import options_board as ob
from src.analytics import options_stance as osn
from src.dashboard.cache.queries import (
    cached_fno_dates_available, cached_option_universe, cached_options_board,
    cached_option_expiry_table, cached_options_lean, cached_options_stance, cached_stage_yards, cached_stock_option_scan,
)

_NAMES = {"NIFTY": "Nifty 50", "BANKNIFTY": "Bank Nifty", "FINNIFTY": "Fin Nifty",
          "MIDCPNIFTY": "Midcap Select", "NIFTYNXT50": "Nifty Next 50",
          "NIFTYFPI": "Nifty India FPI 150"}
_VIEWS = ["Index options", "Stock options", "All stocks", "Expiries"]
_UP, _DN, _FLAT = "#1f9d55", "#d64545", "#3a3f47"
_CE, _PE = "#ef6c57", "#2bb673"
_EFFECT = ["helps it UP", "pushes it DOWN", "no clear effect"]
_WHO = {"Buyers in": "#2e86de", "Buyers out": "#9cc8f0",
        "Writers in": "#e67e22", "Writers out": "#f5c89a"}
_Y_W = 92                      # one label gutter on every chart, so the columns line up
_ALERT_SHOW = 6
_PANELS = 12                   # per-strike panels drawn unasked: 41 of them freeze a laptop browser


# ── small helpers ───────────────────────────────────────────────────────────────────────
def _k(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:,.10g}"


def _n(v, fmt: str = ",.0f", dash: str = "—") -> str:
    return dash if v is None or not np.isfinite(v) else format(v, fmt)


def _short(v) -> str:
    a = abs(v)
    return f"{a / 1e5:.1f}L" if a >= 1e5 else f"{a / 1e3:.0f}k" if a >= 1e3 else f"{a:.0f}"


def _name(symbol: str) -> str:
    return _NAMES.get(symbol, symbol)


def _left(n: int, known: bool = True) -> str:
    if n == 0:
        return "expires today"
    return f"{'' if known else '~'}{n} session{'' if n == 1 else 's'} left"


def _exp_label(r) -> str:
    return f"{r['expiry']:%d %b %Y} · {r['kind']} · {_left(int(r['left']), bool(r['left_known']))}"


def _who(side: str, state) -> str:
    w = ob.STATE_WORD.get(state, "?")
    s = "call" if side == "CE" else "put"
    if w == "·":
        return f"{s} OI hardly changed"
    return f"{s} {w.lower()}" if w not in ("·", "?") else f"{s} OI moved, side unclear"


def _effect(lean: int) -> str:
    return "🟢 helps it UP" if lean > 0 else "🔴 pushes it DOWN" if lean < 0 else "⚪ no clear effect"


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
        if st.button("Try again", key="oa_retry"):
            st.rerun()


def _page(selected_date: date) -> None:
    st.subheader("📊 Options Analysis")
    dates = cached_fno_dates_available()
    if not dates:
        st.warning("No F&O bhavcopy loaded yet. Run `python -m src.cli backfill-fno`.")
        return
    # opens on the sidebar's date; a session whose F&O file has not landed falls back
    start = next((i for i, d in enumerate(dates) if d <= selected_date), 0)
    c1, c2 = st.columns([1, 2.4], vertical_alignment="bottom")
    day = c1.selectbox("Session", dates, index=start, key=f"oa_date_{selected_date}",
                       format_func=lambda d: d.strftime("%d %b %Y (%a)"),
                       help="Follows the sidebar's date; change it here to look further back.")
    view = c2.segmented_control("View", _VIEWS, default=_VIEWS[0], key="oa_view",
                                label_visibility="collapsed") or _VIEWS[0]
    if dates[start] != selected_date:
        st.caption(f"⚠️ No F&O file for {selected_date:%d %b %Y} — showing {dates[start]:%d %b %Y}.")
    # Streamlit forgets a widget the moment a view does not draw it: coming back from All stocks
    # would reset the symbol, expiry and gap. Re-assigning keeps them for the session.
    for k in list(st.session_state):
        if str(k).startswith(('oa_index', 'oa_stock', 'oa_exp_', 'oa_gap_', 'oa_band',)) \
                and k != "oa_exp_idx":
            st.session_state[k] = st.session_state[k]
    uni = cached_option_universe(day)
    if view == "All stocks":
        _scan(day)
    elif view == "Expiries":
        _expiries(day, uni)
    else:
        stock = view == "Stock options"
        opts = uni["stock" if stock else "index"]
        if not opts:
            st.info(f"No {'stock' if stock else 'index'} options for {day:%d %b %Y}.")
            return
        key = "oa_stock" if stock else "oa_index"
        if st.session_state.get(key) not in opts:
            st.session_state[key] = "RELIANCE" if stock and "RELIANCE" in opts else opts[0]
        a, b, c = st.columns([1.2, 1.8, 1.4], vertical_alignment="bottom")
        symbol = a.selectbox("Stock" if stock else "Index", opts, key=key,
                             format_func=lambda s: s if stock else _name(s))
        _board_page(day, symbol, "OPTSTK" if stock else "OPTIDX", b, c)


# ── expiry picker (two of them, kept in step) ───────────────────────────────────────────
def _sync(src: str, dst: str) -> None:
    st.session_state[dst] = st.session_state[src]


def _expiry_pick(box, et: pd.DataFrame, key: str, twin: str, label: str):
    labels = {r["expiry"]: _exp_label(r) for _, r in et.iterrows()}
    opts = list(labels)
    if st.session_state.get(key) not in opts:
        # an expiring contract is settled, so the next one is the one to read
        st.session_state[key] = next((e for e, n in zip(et["expiry"], et["left"]) if n > 0), opts[0])
    return box.selectbox(label, opts, key=key, format_func=lambda e: labels.get(e, str(e)),
                         on_change=_sync, args=(key, twin))


# ── expiry by expiry: one row per contract (the futures page's month-by-month table) ──────
_SN_TINT = {"▲ BULLISH": "background-color:#1f6f43;color:#fff", "▼ BEARISH": "background-color:#7a2a2a;color:#fff"}


def _sn_share(v) -> str:
    return "—" if not np.isfinite(v) else "under 1%" if 0 < v < 0.01 else f"{v:.0%}"


def _sn_px(v: float, ref: float) -> str:
    """A price at the precision its size needs: 24,310 · 1,284 · 412.6 · 86.45."""
    return "—" if not np.isfinite(v) else format(v, ",.0f" if ref >= 1000 else ".1f" if ref >= 200 else ".2f")


def _sn_cells(r, name: str, inst: str = "OPTIDX") -> dict:
    e = pd.Timestamp(r["expiry"])
    S = osn.study_for(inst)
    r = {**r, "oi_share_txt": _sn_share(r["oi_share"])}
    tag = f" ({r['kind']})" if r["slot"] == "big" else ""
    con = f"{osn.SLOT_NAME[r['slot']]} · {e:%d %b}{tag} · {_left(int(r['left']), bool(r['left_known']))}"
    f = lambda v, fmt: format(v, fmt) if v is not None and np.isfinite(v) else "—"   # noqa: E731
    if not np.isfinite(r.get("spot", np.nan)):
        return {"Contract": con, "Share of OI": r["oi_share_txt"], "Positions say": "—"}
    flow = ("—" if not np.isfinite(r["flow5"]) and not np.isfinite(r["flow1"]) else
            (f"{f(r['flow5'], '+.0%')} over {int(r['n_flow'])} session{'s' if r['n_flow'] != 1 else ''}"
             f" · today {f(r['flow1'], '+.0%')}").replace("-", "−"))
    ref = r["spot"]
    if osn.broken(r):                                  # premiums far under any recent move: not a view
        r = {**r, "straddle": np.nan}
    rng = (f"{_sn_px(r['lo'], ref)} – {_sn_px(r['hi'], ref)} (±{r['move_pct']:.2f}%)" if np.isfinite(r["straddle"])
           else "— no at-the-money straddle traded")
    pcr = f"{f(r['pcr'], '.2f')} (was {f(r['pcr_prev'], '.2f')})"
    walls = f"{_k(r['put_wall'])} · {_k(r['call_wall'])}"
    base = r["F"] if np.isfinite(r["F"]) else r["spot"]
    mp = f"{_k(r['max_pain'])} ({(r['max_pain'] / base - 1) * 100:+.1f}%)".replace("-", "−") \
        if np.isfinite(r["max_pain"]) else "—"
    sk = r["skew"]
    skew = ("—" if not np.isfinite(sk) else "even" if abs(sk) < 0.5 else
            f"puts {sk:.1f} pts dearer" if sk > 0 else f"calls {-sk:.1f} pts dearer")
    iv = f"{f(r['iv'], '.1f')}% · {skew}"
    q = r["iv_rv"]
    word = osn.iv_word(q)
    vs = f"{q:.2f}× · {word}" if np.isfinite(q) else "—"
    m = S["wide"].get(r["slot"])
    mid = r["F"] if np.isfinite(r["F"]) else r["spot"]
    wide = (f"{_sn_px(mid - m * r['straddle'], ref)} – {_sn_px(mid + m * r['straddle'], ref)}"
            if m and np.isfinite(r["straddle"]) else "—")
    return {"Contract": con, "Share of OI": r["oi_share_txt"],
            "Positions say": osn.STANCE_CHIP.get(r["stance"], "—"), "Helping − pushing": flow,
            "Range priced to expiry": rng, "Wider range": wide, "PCR": pcr, "Put wall · call wall": walls, "Max pain": mp,
            "ATM IV · skew": iv, "Options' price vs recent moves": vs}


def _lean_cells(r: dict, inst: str) -> dict:
    """The 'next 1-2 days' row: the whole book's last 5 sessions, the 2-session move the options
    price, and what followed the same pattern before. Description: it did not call the next 2 days."""
    S = osn.LEAN_STUDY["OPTSTK" if inst == "OPTSTK" else "OPTIDX"]
    f = lambda v, fmt: format(v, fmt).replace("-", "−") if v is not None and np.isfinite(v) else "—"   # noqa: E731
    word = r.get("word", "no data")
    rel = r.get("rel", "—")
    px = (f"price {f(r['r5'] * 100, '+.1f')}%" + {"with price": " (with it)", "against price": " (against it)",
                                                     "price flat": " (flat)"}.get(rel, "")
          if np.isfinite(r.get("r5", np.nan)) else "price: split / gap")
    flow = f"{f(r['flow'], '+.0%')} all months · {px}" if np.isfinite(r.get("flow", np.nan)) else "—"
    ref = r.get("spot", np.nan)
    mv = r.get("move", np.nan)
    rng = (f"{_sn_px(r['lo'], ref)} – {_sn_px(r['hi'], ref)} (±{mv * 100:.2f}%) · 2 sessions"
           if np.isfinite(mv) else "— no IV")
    wide = f"{_sn_px(r['wlo'], ref)} – {_sn_px(r['whi'], ref)}" if np.isfinite(mv) else "—"
    up, n, base = r.get("up", np.nan), int(r.get("n", 0) or 0), r.get("up_all", np.nan)
    if word in ("no data",):
        odds = "—"
    elif n < 30 or not np.isfinite(up):
        odds = f"too few past cases ({n})"
    else:
        tt, days = r.get("t", np.nan), int(r.get("days", 0) or 0)
        verdict = "stands out" if np.isfinite(tt) and abs(tt) >= osn.LEAN_T else "no real difference"
        odds = f"rose {up * 100:.0f} in 100 · any day {base * 100:.0f} · {verdict} ({n:,} cases)"
    return {"Contract": "next 1–2 days · read on the last 5 sessions", "Share of OI": "all months",
            "Positions say": osn.STANCE_CHIP.get(word, "—"), "Next 2 days, before": odds,
            "Helping − pushing": flow, "Range priced to expiry": rng, "Wider range": wide,
            "PCR": f"{f(r.get('pcr', np.nan), '.2f')} (all months)", "Put wall · call wall": "—", "Max pain": "—",
            "ATM IV · skew": f"{f(r.get('iv', np.nan), '.1f')}% (nearest month)", "Options' price vs recent moves": "—"}


def _sn_open(key: str, tkey: str, exps: list) -> None:
    rows = st.session_state.get(tkey, {}).get("selection", {}).get("rows", [])
    if rows and rows[0] < len(exps) and exps[rows[0]] is not None:     # the 1-2 day row opens nothing
        st.session_state[key] = exps[rows[0]]


def _expiry_table(day: date, symbol: str, key: str, inst: str = "OPTIDX") -> None:
    t = cached_options_stance(day, symbol, inst)
    name = _name(symbol)
    st.markdown(f"**Expiry by expiry — what the positions say** · {name} after the close of {day:%d %b %Y}")
    if t is None or t.empty:
        st.caption("No contract with a session left to read.")
        return
    rows = pd.DataFrame([_sn_cells(r, name, inst) for _, r in t.iterrows()])
    ev = t["event"].fillna("") if "event" in t else pd.Series("", index=t.index)
    exps = list(t["expiry"])
    lean = cached_options_lean(day, symbol, inst)
    if lean:                                         # books with no weekly: the short read on top
        rows.insert(3, "Next 2 days, before", "—")
        rows = pd.concat([pd.DataFrame([_lean_cells(lean, inst)]), rows], ignore_index=True)[rows.columns]
        ev = pd.concat([pd.Series([""]), ev], ignore_index=True)
        exps = [None] + exps
    if ev.str.len().gt(0).any():                     # a stock with a split / bonus / big dividend ahead
        rows.insert(2, "Before expiry", ["⚠ " + x if x else "" for x in ev])
    sty = rows.style.map(lambda v: _SN_TINT.get(v, ""), subset=["Positions say"])
    tkey = f"oa_sn_tbl_{symbol}"
    st.dataframe(sty, hide_index=True, width="stretch", key=tkey, on_select=partial(_sn_open, key, tkey, exps),
                 selection_mode="single-row",
                 column_config={c: st.column_config.TextColumn(c, help=h) for c, h in osn.column_help(inst).items()})
    notes = []
    if ((t["slot"] == "week") & (t["left"] <= 1)).any():
        notes.append("this week's contract has one session left: its positions are mostly settlement, and its "
                     "range is one day's")
    thin = t[t["stance"] == "quiet"]
    if len(thin):
        notes.append("QUIET = under " + f"{osn.FLOW_LOTS:,} contracts or {osn.FLOW_MIN:.0%} of the book changed hands "
                     "with a readable side in 5 sessions: " + ", ".join(f"{pd.Timestamp(e):%d %b}" for e in thin["expiry"]))
    adj = sorted({pd.Timestamp(a) for a in t.get("adjusted", pd.Series(dtype=object)).dropna()})
    if adj:
        notes.append(f"split / bonus / demerger / rights on {adj[-1]:%d %b}: the 5-session read starts after it "
                     "(earlier sessions used other strikes)")
    if t.get("lot") is not None and t["lot"].dropna().nunique() > 1:
        notes.append("lot sizes differ across these contracts (NSE revises lots; later months list the new one): "
                     + ", ".join(f"{pd.Timestamp(e):%b} {int(l):,}" for e, l in zip(t["expiry"], t["lot"]) if pd.notna(l)))
    bad = t[[osn.broken(r) for _, r in t.iterrows()]] if "iv_rv" in t else t.iloc[0:0]
    if len(bad):
        notes.append("option prices far below the stock's recent moves (IV under a quarter of realised) on "
                     + ", ".join(f"{pd.Timestamp(e):%d %b}" for e in bad["expiry"])
                     + ": usually contracts about to be adjusted for a corporate action not in this data — "
                       "ranges blanked, positions unreliable")
    if lean and lean.get("unit_soon") is not None:
        notes.append(f"split / bonus ex {pd.Timestamp(lean['unit_soon']):%d %b}: the price changes units within days — "
                     "the 1–2 day range is in today's units")
    if lean and lean.get("settle"):
        notes.append("an expiry sits inside the 1–2 day row's 5 sessions: part of its positions is roll and "
                     "settlement, and the settled month's flows are no longer in it")
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))
    if lean:
        L = osn.LEAN_STUDY["OPTSTK" if inst == "OPTSTK" else "OPTIDX"]
        st.caption(
            f"**Next 1–2 days row = description, not a call.** On {L['books']} ({L['n']:,} evenings, {L['years']}) the "
            "whole book's 5-session word did not call the next 2 sessions: no word, and no word with or against the "
            f"price, beat the usual rate (largest |t| {L['best_t']:.1f}; 'stands out' needs {osn.LEAN_T:.0f}). The "
            f"word mostly repeats the price: it sided with the 5-session move {L['with_price']:.0%} of the time. "
            f"What holds is the 2-session range the near month's IV prices: the move stayed inside it "
            f"{L['inside']:.0%} of the time, and inside the wider one (×{L['wide']}) "
            + " / ".join(f"{v:.0%}" for v in L["wf"].values()) + " in " + " / ".join(str(y) for y in L["wf"])
            + ", fixed in advance each year. **Against the futures trend:** positions on the other side of the "
            "Futures Analysis stance did not warn of a turn — the trend label flipped a little more often but the "
            "price did not follow, and it added nothing out of sample (30,325 stock trend-days, 2023-26"
            + ("" if inst == "OPTSTK" else "; on these indices 1,597 trend-days since Nov 2024 showed nothing either")
            + ")."
            + (f" Past cases through {lean['through']:%d %b %Y}." if lean.get("through") is not None else ""))
    if inst == "OPTSTK":
        st.caption("Not in this data: the F&O ban list (no new positions while a stock is in it) and results dates "
                   "— a results day inside the range can move the stock past it; check both before using a row.")
    st.caption(osn.verdict_text(inst) + " Click a row to open that contract below. Hover a column title for its "
               "definition and the numbers behind it.")


# ── the board ───────────────────────────────────────────────────────────────────────────
def _board_page(day: date, symbol: str, inst: str, c_exp, c_gap) -> None:
    et = cached_option_expiry_table(day, symbol, inst)
    if et.empty:
        st.info(f"{_name(symbol)} has no open options on {day:%d %b %Y}.")
        return
    key, twin = f"oa_exp_{symbol}", f"oa_exp2_{symbol}"
    exp = _expiry_pick(c_exp, et, key, twin, "Expiry (changes the whole page)")
    probe = cached_options_board(day, symbol, exp, None)
    if not probe:
        st.info("No open positions in this expiry on this session.")
        return
    # "auto", not None: Streamlit draws a stored None as "Choose an option" (nothing picked)
    gaps = ["auto"] + list(probe["gaps"])
    gkey = f"oa_gap_{symbol}"
    if st.session_state.get(gkey) not in gaps:
        st.session_state[gkey] = "auto"
    pick = c_gap.selectbox(
        "Strike gap", gaps, key=gkey,
        format_func=lambda g: f"auto ({_k(probe['auto_gap'])})" if g == "auto" else f"{_k(g)} points",
        help="Auto = the narrowest gap whose 8 strikes either side reach the move the straddle "
             "prices. Round strikes hold most of the open interest.")
    gap = None if pick == "auto" else pick
    _expiry_table(day, symbol, key, inst)
    b = probe if gap is None else cached_options_board(day, symbol, exp, float(gap))
    # kept across indices, expiries and dates; a value from outside (an old session) is reset
    if not ob.BAND_MIN <= (st.session_state.get("oa_band") or 0) <= ob.BAND_MAX:
        st.session_state["oa_band"] = ob.BAND
    band = st.slider(
        "Strikes each side of ATM", ob.BAND_MIN, ob.BAND_MAX, key="oa_band",
        help=f"How many strikes to draw either side of the money (At The Money), on the gap chosen above. "
             f"{ob.BAND} = {2 * ob.BAND + 1} strikes. It changes what is shown, never what is measured: walls, "
             f"'who was active', ⚡ unusual moves and 🏆 records stay on the {2 * ob.BAND + 1} strikes nearest the money.")
    view = ob.view_ladder(b, band)
    b = {**b, "shown": view["strikes"]}
    s = ob.apply_states(b["chain"])
    h = ob.headline(b, s)
    short = [f"{n} {w}" for n, w in ((view["below"], "below"), (view["above"], "above")) if n < band]
    if short and b["center"] is not None:
        st.caption(f"Asked for {band} each side; this expiry has open positions on only {' and '.join(short)} "
                   f"{_k(b['center'])}" + (f" at a gap of {_k(b['gap'])}." if b["gap"] else ".")
                   + (" A smaller strike gap shows more." if b["gap"] and b["gap"] > min(b["gaps"], default=0) else ""))
    _headline(b, h)
    _plain_words(b, h, s)
    if len(b["shown"]) < 2:
        st.info("Too few strikes are open in this expiry to draw a ladder.")
        return
    pick, clicked, bmap = _buckets(b, s)
    _drill(b, h, pick, clicked, bmap, et, key, twin)
    _profile(b, s)
    _trend(b)


def _headline(b: dict, h: dict) -> None:
    ref = f"vs the previous close {_n(h['prev'], ',.2f')}" if np.isfinite(h["prev"]) else None
    chg = h["spot"] - h["prev"]
    with st.container(horizontal=True):
        st.metric(_name(b["symbol"]), _n(h["spot"], ",.2f"),
                  f"{chg:+,.2f} ({chg / h['prev'] * 100:+.2f}%)" if np.isfinite(chg) else None,
                  help={"index": f"Official close, {ref}.",
                        "options": "No close stored: the level the options price.",
                        "mismatch": "Stored close and the options disagree by more than 6%: the "
                                    "level the options price is shown."}[h["src"]])
        st.metric("Expected move by expiry", f"±{_n(h['move'])}" if np.isfinite(h["move"]) else "—",
                  f"±{h['move_pct']:.2f}%" if np.isfinite(h["move_pct"]) else None,
                  delta_color="off", delta_arrow="off",
                  help="Price of the at-the-money call + put (the straddle), around the level "
                       "the options themselves price.")
        for nm, w, tip in (
                ("Put wall", h["put_wall"], "Strike at or below the level with the most put OI on the ladder."),
                ("Call wall", h["call_wall"], "Strike at or above the level with the most call OI on the ladder.")):
            st.metric(nm, _k(w["K"]) if w else "—",
                      f"{w['d_oi']:+,.0f} today" if w and np.isfinite(w["d_oi"]) else None,
                      delta_color="off", help=tip + " Walls tend to follow price; they are not "
                                                    "proven support or resistance.")
        st.metric("PCR", _n(h["pcr"], ".2f"),
                  f"{h['pcr'] - h['pcr_prev']:+.2f}" if np.isfinite(h["pcr"] - h["pcr_prev"]) else None,
                  delta_color="off",
                  help="Put-Call Ratio: put OI ÷ call OI, every strike of this expiry. It rises "
                       "when the index rises; it does not lead it.")
        st.metric("ATM IV", f"{h['iv']:.1f}%" if np.isfinite(h["iv"]) else "—",
                  f"{h['iv'] - h['iv_prev']:+.1f} pts" if np.isfinite(h["iv"] - h["iv_prev"]) else None,
                  delta_color="off",
                  help="Implied volatility at the money, computed here (Black-76 on the options' "
                       "own forward, trading-day clock). Not computed on expiry day.")
        st.metric("Max pain", _k(h["max_pain"]),
                  help="Strike where option holders collect least at expiry.")


def _far_walls(b: dict, s: pd.DataFrame, h: dict) -> str:
    """Strikes the wider view reveals that hold more than the walls near the money."""
    core, out = set(b["ladder"]), []
    d = s[(s["trade_date"] == pd.Timestamp(b["day"])) & s["K"].isin([k for k in b["shown"] if k not in core])]
    for side, w, nm in (("PE", h["put_wall"], "puts"), ("CE", h["call_wall"], "calls")):
        x = d[(d["side"] == side) & ((d["K"] < h["spot"]) if side == "PE" else (d["K"] > h["spot"]))]
        if len(x) and x["oi"].max() > (w["oi"] if w else 0):
            r = x.loc[x["oi"].idxmax()]
            out.append(f"{nm} at **{_k(r['K'])}** ({r['oi']:,.0f} contracts, {abs(r['K'] / h['spot'] - 1):.1%} away; "
                       f"today {_who(side, r['state'])})")
    return ("**Further out** (strikes your wider view adds) there is more: " + ", ".join(out)
            + ". Far round strikes mostly hold cheap wings and hedges.") if out else ""


def _plain_words(b: dict, h: dict, s: pd.DataFrame) -> None:
    nm, left = _name(b["symbol"]), h["left"]
    out = []
    if np.isfinite(h["move"]) and left > 0:
        t = (f"**Range priced to {b['expiry']:%d %b}:** {_k(round(h['lo']))} – {_k(round(h['hi']))}.")
        if b["symbol"] in ("NIFTY", "BANKNIFTY") and left <= 4:
            t += (" Expiry landed inside this range about **61%** of the time (Jan 2022 – Nov 2026); "
                  "80% needs roughly 1.5× the width.")
        out.append(t)
    gap = h["F"] - h["spot"]
    if np.isfinite(gap) and left <= 5 and abs(gap) > 0.001 * h["spot"] and h["src"] == "index":
        out.append(f"**Options price {nm} at {_n(h['F'], ',.0f' if h['F'] >= 1000 else ',.2f')}**, "
                   f"{gap / h['spot'] * 100:+.2f}% from the official close: the two are struck at different moments"
                   + (" (since 3 Aug 2026 the close is an auction price)." if b["day"] >= date(2026, 8, 3) else "."))
    tot = h["bull"] + h["bear"]
    if tot > 0:
        sh = h["bull"] / tot
        side = ("🟢 mostly bullish positions" if sh >= 0.6 else "🔴 mostly bearish positions"
                if sh <= 0.4 else "⚪ both sides about equal")
        out.append(f"**Who was active** ({len(b['ladder'])} strikes nearest the money): {side} — {h['bull']:,.0f} contracts "
                   f"helping it up, {h['bear']:,.0f} pushing it down. Calls "
                   f"{_n(h['d_call'], '+,.0f')}, puts {_n(h['d_put'], '+,.0f')} across the whole expiry.")
    cw, pw = h["call_wall"], h["put_wall"]
    if cw and pw:
        out.append(
            f"**Heaviest strikes:** puts at **{_k(pw['K'])}** ({(h['spot'] - pw['K']) / h['spot'] * 100:.1f}% "
            f"below; today {_who('PE', pw['state'])}), calls at **{_k(cw['K'])}** "
            f"({(cw['K'] - h['spot']) / h['spot'] * 100:.1f}% above; today {_who('CE', cw['state'])}).")
    far = _far_walls(b, s, h)
    if far:
        out.append(far)
    if np.isfinite(h["max_pain"]) and 0 < left <= 3 and b["symbol"] in ("NIFTY", "BANKNIFTY"):
        out.append(f"**Max pain {_k(h['max_pain'])}** is {abs(h['max_pain'] - h['spot']) / h['spot'] * 100:.1f}% "
                   f"{'above' if h['max_pain'] > h['spot'] else 'below'}. In the last 3 sessions "
                   "expiry moved toward it only 48-49% of the time: a coin flip, not a magnet.")
    flags = []
    if left == 0:
        flags.append("expiry day of this contract: positions are being settled, so every "
                     "reading here is mostly closing, not a view")
    d = s[(s["trade_date"] == pd.Timestamp(b["day"])) & s["K"].isin(b["ladder"])]
    if d["vol"].sum() < (5000 if b["inst"] == "OPTIDX" else 500):
        flags.append(f"thin contract: only {d['vol'].sum():,.0f} contracts traded on the ladder, "
                     "so premiums (and the colours built on them) are unreliable")
    if tot > 0 and h["unclear"] > 0.25 * (tot + h["unclear"]):
        flags.append(f"{h['unclear']:,.0f} contracts moved at strikes that did not trade on both "
                     "days: buyer or writer cannot be told")
    if b["adjusted"]:
        flags.append(f"split / bonus / demerger / rights on {b['adjusted']:%d %b}: earlier sessions used other strikes "
                     "and are left out; unusual moves are not judged")
    if b.get("off_money"):
        flags.append(f"no open strike near the money: the ladder's centre {_k(b['center'])} is "
                     f"{abs(b['center'] / h['spot'] - 1):.1%} away, so 'Best' here is not at the money")
    if b["missing"]:
        flags.append("no F&O file for " + ", ".join(f"{x:%d %b}" for x in b["missing"][-3:]))
    if not b["lot"]:
        flags.append("lot size could not be read: OI is in shares")
    if h["src"] == "mismatch":
        flags.append("the stored close belongs to another price series; the options' own level is used")
    if np.isfinite(h["share"]) and h["share"] < 0.35:
        flags.append(f"the ladder holds {h['share']:.0%} of this expiry's OI")
    with st.container(border=True):
        st.markdown(f"**In plain words** — {nm}, {b['expiry']:%d %b %Y} {b['kind']} contract, "
                    f"after the close of {b['day']:%a %d %b}"
                    + (f" · lot {b['lot']:,}" if b["lot"] else ""))
        st.markdown("\n".join(f"- {x}" for x in out) or "- Nothing traded enough to say anything.")
        if flags:
            st.markdown(" · ".join(f":orange[⚠ {f}]" for f in flags))
        st.caption("Description of positions, not a forecast. OI is in contracts (lots). A buyer "
                   "and a writer stand on both sides of every contract: the words say which side "
                   "the price suggests was the keener one.")


# ── buckets ─────────────────────────────────────────────────────────────────────────────
def _buckets(b: dict, s: pd.DataFrame) -> tuple:
    day = s[s["trade_date"] == pd.Timestamp(b["day"])]
    bmap = ob.bucket_map(b["shown"], b["center"])
    bt = ob.bucket_table(day, bmap, b["center"])
    if len(bt) > 1:
        # every strike on screen as one row: it adds up the buckets above and opens all of them
        bt = pd.concat([bt, _all_row(bt, b["shown"], b["center"])], ignore_index=True)
    n_good = sum(1 for x in bmap.values() if x == "Good")
    st.markdown("#### Strike buckets — Best / Better / Good")
    st.caption(f"By distance from the money, centred on **{_k(b['center'])}** (the open strike nearest "
               "the close): **Best** = centre ± 3 strikes, **Better** = the next 2 either side, "
                              + (f"**Good** = the {n_good} beyond" if n_good else "no strikes beyond (slide wider for **Good**)")
               + ", **All** = every strike shown. Click a row to open it below.")
    cc = st.column_config
    whole, chg = "%,.0f", "%+,.0f"
    cfg = {c: cc.NumberColumn(c, format=whole, help="Contracts, every strike of the bucket.")
           for c in ("Call OI", "Put OI", "Call volume", "Put volume")}
    cfg |= {c: cc.NumberColumn(c, format=chg, help="Contracts added (+) or cut (−) since yesterday's close.")
            for c in ("Call OI change", "Put OI change")}
    cfg["Calls − puts"] = cc.NumberColumn("Calls − puts", format=chg,
                                          help="Call OI change minus put OI change.")
    cfg |= {c: cc.NumberColumn(c, format="%.2f", help="Put OI ÷ call OI in this bucket.")
            for c in ("PCR", "PCR yesterday")}
    cfg["Today"] = cc.TextColumn("Today", help="Which side added more contracts (within 10% = "
                                 "balanced). Put side heavier is usually read as support; it "
                                 "mirrors the move rather than leading it.")
    ev = st.dataframe(bt, column_config=cfg, hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row",
                      key=(tkey := f"oa_bkt_{b['symbol']}_{b['expiry']}_{b['day']}_{b['gap']}_{len(b['shown'])}"))
    rows = list(ev.selection.rows)
    ok = bool(rows) and rows[0] < len(bt)
    names = bt["Bucket"].tolist()
    pick = names[rows[0]] if ok else names[0]
    # the table is a new widget when the slider, gap, expiry or date moves, and a new widget has
    # no selection: carry the open bucket over instead of jumping back to Best on every step.
    last = st.session_state.get("_oa_pick")
    if not ok and last and last[0] != tkey and last[1] in names:
        pick = last[1]
        st.session_state["_oa_carry"] = tkey
    elif not ok and last and st.session_state.get("_oa_carry") == tkey and last[1] in names:
        pick = last[1]                         # later reruns of the same, still untouched, table
    elif ok:
        st.session_state["_oa_carry"] = None
    st.session_state["_oa_pick"] = (tkey, pick)
    return pick, ok or pick != names[0], bmap


def _all_row(bt: pd.DataFrame, ks: list, center) -> pd.DataFrame:
    t = {c: bt[c].sum(min_count=1) for c in ("Call OI", "Put OI", "Call OI change", "Put OI change",
                                             "Calls − puts", "Call volume", "Put volume")}
    co, po, cd, pdl = (float(t[c]) for c in ("Call OI", "Put OI", "Call OI change", "Put OI change"))
    return pd.DataFrame([{**t, "Bucket": "All", "Strikes": ob.split_center(ks, center), "Today": ob._lean_word(cd, pdl),
                          "PCR": po / co if co > 0 else np.nan,
                          "PCR yesterday": (po - pdl) / (co - cd) if co - cd > 0 else np.nan}])[list(bt.columns)]


# ── drill-down ──────────────────────────────────────────────────────────────────────────
def _drill(b: dict, h: dict, pick: str, clicked: bool, bmap: dict, et, key, twin) -> None:
    now = b["summary"].iloc[-1]
    ks, added = (sorted(bmap), []) if pick == "All" else ob.drill_strikes(bmap, pick, now["low"], now["high"])
    title = f"{pick} + {len(added)} toward the day's range" if added else pick
    with st.container(border=True):
        st.markdown(f"#### 🔎 {title} — {len(ks)} strikes, one by one"
                    + ("" if clicked else " · :gray[click a row above to open Better, Good or All]"))
        if added:
            st.caption(f"The day ran {_n(now['low'])}–{_n(now['high'])}, so {', '.join(map(_k, added))} "
                       f"{'is' if len(added) == 1 else 'are'} added: two strikes stay beyond the one nearest the low and the high, as far as the strikes shown reach.")
        c1, c2 = st.columns(2)
        by = c1.segmented_control(
            "Judge by", ["premium", "IV"], default="premium", key="oa_by",
            format_func=lambda x: "premium (as sites do)" if x == "premium" else "IV pressure (experimental)",
            help="Premium: OI change × premium change. It mostly restates the day's candle. IV "
                 "pressure: the strike's implied volatility change with the index move's slide "
                 "along the smile taken out; paid up = buyers, cheapened = writers.") or "premium"
        span = c2.segmented_control(
            "Sessions", ["cycle", 5, 10, 20, 40], default=10, key="oa_span",
            format_func=lambda x: "this cycle" if x == "cycle" else f"last {x}",
            help="This cycle = the sessions since the previous expiry.") or 10
        if by == "IV" and h["left"] == 0:
            st.caption("⚠️ Expiry day: IV has no meaning with no time left, so today's column is blank.")
        s = ob.apply_states(b["chain"], by)
        days = _span_days(b, span)
        _strike_table(b, s, ks, by, h)

        v = s[s["K"].isin(ks) & s["trade_date"].isin(days)].copy()
        if v.empty:
            st.caption("No positions at these strikes in the sessions shown.")
            return
        blk = {d: f"{d:%d %b}" for d in days}
        yard = b["yard"]
        today = s[s["trade_date"] == pd.Timestamp(b["day"])]
        # judged: the 17 nearest the money always, plus whatever the wider view adds
        al = ob.unusual_cells(today, sorted({*b["ladder"], *b["shown"]}), yard, b["lot"],
                              ob.ALERT_MIN_LOTS[b["inst"]], b["ladder"])
        flagged = set(zip(al["K"], al["side"]))
        # nearest over EVERYTHING shown: inside Better or Good alone, the closest of THEIR strikes
        # used to wear the ◀ although the close was three strikes away
        near = ob.pick_center(b["shown"], h["spot"])
        op = ob.pick_center(b["shown"], now["open"]) if np.isfinite(now["open"]) else None

        def lab(k):
            return _k(k) + (" ★" if k == op else "") + (" ◀" if k == near else "")

        st.markdown(f"**Who did what, session by session** — {title}")
        x = alt.X("blk:O", title=None, sort=list(blk.values()), scale=alt.Scale(domain=list(blk.values())),
                  axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap=True))
        _index_strip(b, days, blk, x)
        _futures_strip(b, days, blk, x)
        for side, name in (("CE", "CALLS"), ("PE", "PUTS")):
            if side == "PE":
                m, e, _ = st.columns([1.1, 1.7, 1.6], vertical_alignment="center")
                chg = h["spot"] - h["prev"]
                m.metric(_name(b["symbol"]), _n(h["spot"], ",.2f"),
                         f"{chg:+,.2f} ({chg / h['prev'] * 100:+.2f}%)" if np.isfinite(chg) else None)
                st.session_state[twin] = st.session_state[key]
                _expiry_pick(e, et, twin, key, "Expiry (changes the whole page)")
            st.markdown(f"**{name}** · expiry {b['expiry']:%d %b %Y} · {b['kind']} · {_left(h['left'], b['known'])}")
            _grid(b, v[v["side"] == side], ks, lab, blk, x, flagged, by)
        st.markdown(":green-background[ helps it UP ] &nbsp; :red-background[ pushes it DOWN ] &nbsp; "
                    ":gray-background[ no clear effect ] &nbsp; :orange[▢] strike nearest that session's close")
        st.caption(
            "**Buyers in** (B+) = new longs, they paid up · **Writers in** (W+) = new shorts, they "
            "sold · **Writers out** (W−) = shorts buying back · **Buyers out** (B−) = longs selling. "
            "Green for calls: buyers in, writers out; for puts: writers in, buyers out. '·' = OI "
            f"changed under {ob.OI_FLOOR:.0%}, '?' = no premium to compare (the strike did not trade on both days) or, by IV, too small to call. Each "
            "column is one session, close to close. ★ strike nearest the open, ◀ nearest the close, "
            "⚡ unusual. Hover a cell for the numbers.")
        _day_total(today[today["K"].isin(ks)], ks, lab, title)
        _tug(v, blk, x, title)
        _alerts(b, s, by, al, days, "this cycle" if span == "cycle" else f"the last {len(days)} sessions")
        _records(b, s)
        _drivers(b, s, ks, lab, flagged, h, now, et, key)
        st.caption(
            "⚠️ **What the colours can and cannot tell.** Tested on every session of Jan 2022 – Nov "
            "2026 with this page's own code (nearest expiry, 17 strikes). **Premium:** the day's net "
            "colour had the same sign as the index's move on **91%** (Nifty) and **92%** (Bank) of "
            "days — it redraws the candle. For the NEXT day it said nothing beyond the move itself "
            "(Nifty rank −0.01, t −0.4; Bank −0.06, t −2.0, the wrong way). **IV pressure:** also "
            "nothing for the next day (t −0.2 / +0.2). **Fresh %** (OI change ÷ volume) is the solid "
            "number: most volume is intraday churn that leaves no position.")


def _strike_table(b: dict, s: pd.DataFrame, ks: list, by: str, h: dict) -> None:
    t = ob.strike_table(s[s["trade_date"] == pd.Timestamp(b["day"])], ks)
    near = ob.pick_center(b["shown"], h["spot"])
    t.insert(0, "Strike", [_k(k) + (" ◀" if k == near else "") for k in t["K"]])
    lead = ["Strike", "Call who", "Put who", "Strike says", "Call OI change", "Put OI change",
            "Calls − puts"]
    t = t[lead + [c for c in t.columns if c not in lead and c != "K"]]
    cc, cfg = st.column_config, {}
    for c in t.columns:
        if c.endswith("OI change") or c == "Calls − puts":
            cfg[c] = cc.NumberColumn(c, format="%+,.0f")
        elif c.endswith(" OI") or c.endswith("volume"):
            cfg[c] = cc.NumberColumn(c, format="%,.0f")
        elif c.endswith("premium change"):
            cfg[c] = cc.NumberColumn(c, format="%+,.2f", help="₹, since yesterday's close. Blank when "
                                     "the strike did not trade on both days.")
        elif c.endswith("premium"):
            cfg[c] = cc.NumberColumn(c, format="%,.2f", help="Closing premium. Blank when untraded.")
        elif c.endswith("fresh %"):
            cfg[c] = cc.NumberColumn(c, format="%+.1f%%", help="OI change ÷ volume. Near 0% = churn "
                                     "that left no position: the state means little.")
        elif c == "IV":
            cfg[c] = cc.NumberColumn("IV %", format="%.1f", help="One per strike (put-call parity), "
                                     "from the out-of-the-money side.")
        elif c == "Strike says":
            cfg[c] = cc.TextColumn(c, help=f"Call and put states together, judged by {by}.")
    st.dataframe(t, column_config=cfg, hide_index=True, width="stretch",
                 height="content" if len(t) <= 21 else 780)


def _index_strip(b: dict, days: list, blk: dict, x) -> None:
    m = b["summary"].set_index("trade_date").reindex(days)
    d = pd.DataFrame({"blk": [blk[i] for i in days], "pts": (m["spot"] - m["prev"]).to_numpy(),
                      "u": m["spot"].to_numpy(), "hi": m["high"].to_numpy(), "lo": m["low"].to_numpy(),
                      "pct": ((m["spot"] / m["prev"] - 1) * 100).to_numpy()})
    if d["pts"].notna().sum() == 0:
        return
    nm = _name(b["symbol"])
    st.markdown(f"**{nm.upper()}** — bars: {"points" if b["inst"] == "OPTIDX" else "₹"} gained or lost that session, "
                f":yellow[●] line: {nm}'s close")
    d["lbl"] = [_n(v, "+,.0f" if abs(v) >= 10 else "+,.1f", "") for v in d["pts"]]
    lim = max(float(np.nanmax(np.abs(d["pts"]))), 1e-6) * 1.3
    ax = x.axis(None)
    tip = [alt.Tooltip("blk:N", title="session"), alt.Tooltip("pts:Q", title="move", format="+,.2f"),
           alt.Tooltip("pct:Q", title="move %", format="+.2f"), alt.Tooltip("u:Q", title="close", format=",.2f"),
           alt.Tooltip("hi:Q", title="high", format=",.2f"), alt.Tooltip("lo:Q", title="low", format=",.2f")]
    y = alt.Y("pts:Q", title=None, scale=alt.Scale(domain=[-lim, lim]),
              axis=alt.Axis(format="+,.0f", minExtent=_Y_W, maxExtent=_Y_W, tickCount=5))
    e = d.dropna(subset=["pts"])
    layers = [alt.Chart(e).mark_bar(opacity=0.85).encode(
        x=ax, y=y, tooltip=tip,
        color=alt.condition("datum.pts >= 0", alt.value(_UP), alt.value(_DN)))]
    if len(days) <= 24:
        t = dict(fontSize=10, fontWeight="bold", color="#e6e6e6")
        layers += [alt.Chart(e[e["pts"] >= 0]).mark_text(baseline="bottom", dy=-3, **t).encode(x=ax, y=y, text="lbl:N"),
                   alt.Chart(e[e["pts"] < 0]).mark_text(baseline="top", dy=3, **t).encode(x=ax, y=y, text="lbl:N")]
    u = d.dropna(subset=["u"])
    chart = alt.layer(*layers)
    if len(u) > 1:
        lo, hi = float(u["u"].min()), float(u["u"].max())
        rng = max(hi - lo, 1e-6)
        yu = alt.Y("u:Q", axis=None, scale=alt.Scale(domain=[lo - rng * 0.35, hi + rng * 0.35], zero=False, nice=False))
        line = alt.layer(alt.Chart(u).mark_line(color="#ffffff", strokeWidth=1.5, opacity=0.8).encode(x=ax, y=yu),
                         alt.Chart(u).mark_point(filled=True, size=40, color="#ffd54f", opacity=1)
                         .encode(x=ax, y=yu, tooltip=tip))
        chart = alt.layer(chart, line).resolve_scale(y="independent")
    st.altair_chart(chart.properties(height=190), width="stretch")


def _futures_strip(b: dict, days: list, blk: dict, x) -> None:
    f = b["futures"]
    f = f[f["trade_date"].isin(days)].copy() if not f.empty else f
    if f.empty or f["oi"].sum() <= 0:
        return
    words = {"Long build-up": ("Long build", 1), "Short build-up": ("Short build", -1),
             "Short covering": ("Covering", 1), "Long unwinding": ("Unwinding", -1),
             "Quiet": ("·", 0), "Unclear": ("?", 0), "Roll": ("settle", 0)}
    f["blk"], f["row"] = f["trade_date"].map(blk), "FUTURES"
    f["word"] = [words[w][0] for w in f["state"]]
    f["effect"] = [_EFFECT[0] if words[w][1] > 0 else _EFFECT[1] if words[w][1] < 0 else _EFFECT[2]
                   for w in f["state"]]
    if len(days) > 14:
        f["word"] = f["state"].map({"Long build-up": "LB", "Short build-up": "SB", "Short covering": "SC",
                                    "Long unwinding": "LU", "Quiet": "·", "Unclear": "?", "Roll": "set"})
    base = alt.Chart(f).encode(x=x.axis(None), y=alt.Y("row:N", title=None, axis=alt.Axis(
        labelFontSize=11, labelFontWeight="bold", minExtent=_Y_W, maxExtent=_Y_W)))
    tip = [alt.Tooltip("blk:N", title="session"), alt.Tooltip("state:N"),
           alt.Tooltip("d_px:Q", title="price change", format="+,.2f"),
           alt.Tooltip("d_oi:Q", title="OI change, all months (contracts)", format="+,.0f"),
           alt.Tooltip("oi:Q", title="OI, all months", format=",.0f")]
    st.altair_chart((base.mark_rect(stroke="#0e1117").encode(color=_colour(), tooltip=tip)
                     + base.mark_text(fontSize=10, fontWeight="bold", color="#fff").encode(text="word:N"))
                    .properties(height=62), width="stretch")


def _colour():
    return alt.Color("effect:N", legend=None, scale=alt.Scale(domain=_EFFECT, range=[_UP, _DN, _FLAT]))


def _grid(b: dict, d: pd.DataFrame, ks: list, lab, blk: dict, x, flagged: set, by: str) -> None:
    d = d.copy()
    n = len(blk)
    d["blk"], d["strike"] = d["trade_date"].map(blk), [lab(k) for k in d["K"]]
    d["effect"] = np.select([d["lean"] > 0, d["lean"] < 0], _EFFECT[:2], _EFFECT[2])
    d["cell"] = d["word"] if n <= 11 else d["word"].map(ob.SHORT_WORD).fillna("")
    hot = (d["trade_date"] == pd.Timestamp(b["day"])) & np.array([(k, s) in flagged for k, s in zip(d["K"], d["side"])], dtype=bool)
    d["cell"] = np.where(hot, "⚡" + d["cell"].astype(str), d["cell"])
    d["who"] = np.where(d["is_new"] & (d["state"] == "Unclear"), "new strike", d["word"])
    d["fresh"] = (d["d_oi"] / d["vol"].where(d["vol"] > 0))
    spot = b["summary"].set_index("trade_date")["spot"]
    half = min(np.diff(sorted(ks)), default=0) / 2
    d["here"] = [np.isfinite(spot.get(t, np.nan)) and k == ob.pick_center(ks, spot[t])
                 and abs(k - spot[t]) <= half * 1.001 for t, k in zip(d["trade_date"], d["K"])]
    order = [lab(k) for k in sorted(ks)]
    y = alt.Y("strike:N", sort=order, title=None, scale=alt.Scale(domain=order),
              axis=alt.Axis(labelFontSize=12, labelFontWeight="bold", labelOverlap=False,
                            minExtent=_Y_W, maxExtent=_Y_W))
    tip = [alt.Tooltip("trade_date:T", title="session", format="%a %d %b"), alt.Tooltip("strike:N"),
           alt.Tooltip("who:N"), alt.Tooltip("d_oi:Q", title="OI change (contracts)", format="+,.0f"),
           alt.Tooltip("oi:Q", title="OI", format=",.0f"),
           alt.Tooltip("d_px:Q", title="premium change ₹", format="+,.2f"),
           alt.Tooltip("px:Q", title="premium ₹", format=",.2f"),
           alt.Tooltip("iv:Q", title="IV %", format=".1f"),
           alt.Tooltip("ivp:Q", title="IV pressure (pts)", format="+.1f"),
           alt.Tooltip("vol:Q", title="volume", format=",.0f"),
           alt.Tooltip("fresh:Q", title="fresh (OI change ÷ volume)", format="+.1%")]
    cols = ["blk", "strike", "effect", "cell", "who", "trade_date", "d_oi", "oi", "d_px", "px", "iv",
            "ivp", "vol", "fresh", "here"]
    base = alt.Chart(d[cols]).encode(x=x, y=y)
    ch = (base.mark_rect(stroke="#0e1117", strokeWidth=1).encode(color=_colour(), tooltip=tip)
          + base.transform_filter("datum.here").mark_rect(filled=False, stroke="#ffb74d", strokeWidth=2)
          + base.mark_text(fontSize=12 if n <= 11 else 10, fontWeight="bold", color="#ffffff")
          .encode(text="cell:N"))
    st.altair_chart(ch.properties(height=(38 if len(ks) <= 17 else 27) * len(ks) + 26), width="stretch")


def _day_total(today: pd.DataFrame, ks: list, lab, title: str) -> None:
    with st.expander(f"Today per strike — who did what, in contracts ({title})"):
        f = ob.day_flow(today)
        if f.empty:
            st.caption("No position change big enough to name at these strikes today.")
            return
        f["strike"] = [lab(k) for k in f["K"]]
        f["panel"] = f["side"].map({"CE": "CALLS", "PE": "PUTS"})
        f["effect"] = np.where(f["signed"] > 0, "helps it UP", "pushes it DOWN")
        ch = alt.Chart(f).mark_bar().encode(
            y=alt.Y("strike:N", sort=[lab(k) for k in sorted(ks)], title=None),
            x=alt.X("v:Q", title="contracts", axis=alt.Axis(format="~s")),
            color=alt.Color("word:N", title=None, scale=alt.Scale(domain=list(_WHO), range=list(_WHO.values())),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["panel:N", "strike:N", alt.Tooltip("word:N", title="who"),
                     alt.Tooltip("v:Q", title="contracts", format=",.0f"), alt.Tooltip("effect:N", title="effect")],
        ).properties(width=430, height=30 * len(ks)).facet(
            column=alt.Column("panel:N", title=None, sort=["CALLS", "PUTS"]))
        st.altair_chart(ch, width="content")


def _tug(v: pd.DataFrame, blk: dict, x, title: str) -> None:
    bb = ob.bull_bear(v)
    if bb.empty or not (bb["bull"].sum() + bb["bear"].sum()):
        return
    bb["blk"] = bb["trade_date"].map(blk)
    long = pd.concat([bb.assign(kind="bullish contracts", v=bb["bull"]),
                      bb.assign(kind="bearish contracts", v=-bb["bear"])])
    st.markdown(f"**Tug of war in {title}: bullish vs bearish contracts per session**")
    bars = alt.Chart(long).mark_bar(opacity=0.85).encode(
        x=x, y=alt.Y("v:Q", title=None, axis=alt.Axis(format="~s", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(
            domain=["bullish contracts", "bearish contracts"], range=[_UP, _DN]),
            legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("blk:N", title="session"), alt.Tooltip("bull:Q", title="bullish", format=",.0f"),
                 alt.Tooltip("bear:Q", title="bearish", format=",.0f"),
                 alt.Tooltip("net:Q", title="net", format="+,.0f")])
    tick = alt.Chart(bb).mark_tick(color="#ffffff", thickness=3, size=26).encode(x=x, y="net:Q")
    st.altair_chart((bars + tick).properties(height=220), width="stretch")
    r = bb.iloc[-1]
    st.caption(f"White tick = the difference. Last session ({r['blk']}): {r['bull']:,.0f} bullish vs "
               f"{r['bear']:,.0f} bearish contracts → **"
               + ("bulls ahead" if r["net"] > 0 else "bears ahead" if r["net"] < 0 else "even")
               + "**. OI activity grows toward expiry, so later bars are taller by nature.")


# ── ⚡ unusual moves + every strike-session ranked (the Index F&O page's ranked blocks) ──────
# One session here is one block there. "Unusual for its time" = against the SAME stage
# (sessions left to expiry) of the last 8 expiries of the same kind: OI activity grows toward
# expiry, so a raw size ranking is mostly a calendar of the last days.
_TIP_CSS = """<style>
.oal{position:relative;display:block}
.oah{border-bottom:1px dotted #8b98a5;cursor:help}
.oah>.oat{display:none;position:absolute;left:0;top:100%;z-index:9999;max-width:640px;
padding:8px 12px;border-radius:6px;background:#22303f;color:#f2f5f8;font-size:13px;
font-weight:400;line-height:1.45;border:1px solid #5b6b7b;white-space:normal}
.oah:hover>.oat,.oah:focus>.oat{display:block}
</style>"""
_RANK_STYLE = ("color:#4da3ff;font-weight:700;display:inline-block;min-width:3.2em;"
               "font-variant-numeric:tabular-nums")
_LEAN_COLOR = {True: "#21c354", False: "#ff4b4b"}
_NOTE_ORANGE = "#ffbd45"
_WHO_NOTE = ("**Who traded is not in NSE's data.** Every contract has a buyer and a writer; the "
             "word after → is an inference, not a fact. Opened or closed comes from the OI; buyers "
             "or writers from the premium (or, judged by IV, from IV pressure). Hover it for how it "
             "was reached and what it is worth, and the other dotted words for their numbers. Never "
             "a forecast: the day's colour matched the index candle on 91% of Nifty days "
             "(Jan 2022 – Nov 2026) and said nothing about the next day.")


def _tip(text: str, tip: str) -> str:
    """Text with a hover box (focusable: a tap works too)."""
    if not tip:
        return text
    tip = tip.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<span class="oah" tabindex="0">{text}<span class="oat">{tip}</span></span>'


def _tip_line(ln: str) -> None:
    st.markdown(f'<span class="oal">{ln}</span>' if 'class="oah"' in ln else ln,
                unsafe_allow_html=True)


def _fin(x) -> bool:
    return x is not None and not pd.isna(x) and np.isfinite(float(x))


def _dm(d) -> str:
    return f"{pd.Timestamp(d):%d %b}"


def _stage(left: int) -> str:
    return {0: "expiry day", 1: "the day before expiry"}.get(int(left), f"{int(left)} sessions before expiry")


def _at(left: int) -> str:
    return "on " + _stage(left) if int(left) <= 1 else "at " + _stage(left)


def _back_note(tb) -> str:
    """What became of a session's OI change since, in contracts. Empty while it mostly stands
    (75-150% left) and half was never gone. An opening move can be closed again or grow on; a
    closing one can be refilled — partly, back to where it started, or past it — or go on."""
    if not tb:
        return ""
    d, left = tb["d_oi"], tb["left"]
    a, since, opened = abs(d), (left - 1) * d, d > 0
    if tb["t"] is None and 0.75 <= left < 1.5:
        return ""
    if left >= 1.5:
        s = f"built again: {since:+,.0f} more since" if opened else f"closing went on: {since:+,.0f} more since"
        return (f"half of it was gone by {_dm(tb['t'])}, " if tb["t"] is not None and opened
                else f"half refilled by {_dm(tb['t'])}, " if tb["t"] is not None else "") + s
    if left <= 0:
        when = f" by {_dm(tb['t0'])}" if tb.get("t0") is not None else ""
        beyond = -left * a
        if opened:
            return f"all of it closed again{when}" + (f" · OI now {beyond:,.0f} below where it started"
                                                       if left < -0.05 else "")
        return f"refilled{when}" + (f" · now {beyond:+,.0f} above where it started" if left < -0.05
                                    else " · back where it started")
    pre = ((f"half of it was gone by {_dm(tb['t'])} · " if opened else f"half refilled by {_dm(tb['t'])} · ")
           if tb["t"] is not None else "")
    return pre + (f"{since:+,.0f} since · {left * a:,.0f} of it still there ({left:.0%})" if opened else
                  f"{since:+,.0f} since · {left * a:,.0f} still closed ({left:.0%})")


def _back_tip(tb, side: str) -> str:
    if not tb:
        return ""
    nm = "call" if side == "CE" else "put"
    d, end, now, left = tb["d_oi"], tb["end"], tb["now"], tb["left"]
    a, pre, since = abs(d), end - d, now - end
    if d > 0:
        s = (f"That session the strike's open {nm}s went up by {a:,.0f} ({pre:,.0f} → {end:,.0f}): "
             f"{a:,.0f} new contracts were opened. At the close of {_dm(tb['tn'])} there are {now:,.0f} "
             f"({since:+,.0f} since). ")
        s += (f"More were opened after it: {since:,.0f} on top of the session's {a:,.0f}." if left >= 1.5 else
              f"So all {a:,.0f} have closed again" + (f" by {_dm(tb['t0'])}" if tb.get("t0") is not None else "")
              + (f", and {-left * a:,.0f} more besides." if left < -0.05 else ".") if left <= 0 else
              f"So {left * a:,.0f} of the {a:,.0f} still stand ({left:.0%})." if left < 1 else
              f"So all {a:,.0f} still stand, and {since:,.0f} more were opened.")
    else:
        s = (f"That session the strike's open {nm}s went down by {a:,.0f} ({pre:,.0f} → {end:,.0f}): "
             f"{a:,.0f} contracts were closed. At the close of {_dm(tb['tn'])} there are {now:,.0f} "
             f"({since:+,.0f} since). ")
        s += (f"Closing went on after it: {-since:,.0f} more closed." if left >= 1.5 else
              f"So new contracts replaced all {a:,.0f}" + (f" by {_dm(tb['t0'])}" if tb.get("t0") is not None else "")
              + (f", and {-left * a:,.0f} more were opened on top." if left < -0.05 else ".") if left <= 0 else
              f"So {(1 - left) * a:,.0f} have been replaced and {left * a:,.0f} are still closed ({left:.0%})."
              if left < 1 else f"So none were replaced, and {-since:,.0f} more closed.")
    return s + (" OI activity grows toward expiry, so far-from-expiry moves are usually built on. NSE gives "
                "one total per strike: this shows how that total moved, not whether the same traders "
                "came back or left.")


def _cell_tips(r, b: dict, by: str) -> dict:
    nm, t = "call" if r.side == "CE" else "put", {}
    who = _name(b["symbol"])
    if _fin(r.d_px) and _fin(r.px0):
        s = f"This {nm} closed at {r.px:,.2f}, from {r.px0:,.2f} the session before."
        if _fin(r.d_spot):
            s += f" {who} moved {r.d_spot:+,.2f} that session"
            dd = np.sign(r.d_spot) * (1 if r.side == "CE" else -1) * np.sign(r.d_px)
            s += (", which by itself moves this premium that way: the premium alone does not say who "
                  "traded." if dd > 0 else ", which by itself moves this premium the OTHER way: something "
                  "besides the price moved it (demand, supply, or time running out)." if dd < 0 else ".")
        t["px"] = s
    if _fin(r.d_iv):
        s = (f"IV is the price with {who}'s move taken out, one per strike (from its out-of-the-money "
             f"side). It went from {r.iv0:.1f}% to {r.iv:.1f}%: "
             + ("dearer, which points to buyers pushing (or writers buying back)." if r.d_iv > 0 else
                "cheaper, which points to writers pushing (or buyers selling out)."))
        if _fin(r.ivp):
            s += (f" With the slide along the smile taken out (IV pressure, what 'Judge by IV' uses) it is "
                  f"{r.ivp:+.1f} pts" + (f", under {ob.IV_BAND} pts: too small to call." if abs(r.ivp) < ob.IV_BAND else "."))
        t["iv"] = s
    if _fin(r.vol) and r.vol > 0:
        t["vol"] = (f"{r.vol:,.0f} contracts traded and OI changed by {r.a:,.0f} ({r.a / r.vol:.1%} of it). "
                    "The rest changed hands, or was opened and closed inside the session: it left no position.")
    if r.state in ob._NAMED:
        up = r.lean > 0
        s = f"Contracts were {'OPENED' if r.d_oi > 0 else 'CLOSED'}: the OI says so. "
        s += ("Buyers or writers comes from the premium: up = the keener side paid up, down = it sold. A "
              "premium mostly follows the price: on this page the day's colour had the index candle's sign "
              "on 91% of Nifty days and 92% of Bank Nifty days (Jan 2022 – Nov 2026), and said nothing about "
              "the next day." if by == "premium" else
              "Buyers or writers comes from IV pressure: dearer for its risk = buyers pushing, cheaper = "
              "writers. Tested Jan 2022 – Nov 2026 on this page: nothing for the next day (t −0.2 / +0.2).")
        t["who"] = s + (f" {'Green' if up else 'Red'} is what the word means by the textbook "
                        f"({'up' if up else 'down'} for {who}: call buying, put writing and their unwinding "
                        "read as up), not a forecast.")
    return t


def _cant_tell(r, by: str) -> str:
    if r.is_new:
        return "new strike: nothing to compare"
    if r.state == "Quiet":
        return "small for the strike's OI"
    if by == "IV":
        return ("expiry day: IV has no meaning" if r.left == 0 else
                "IV pressure too small or not computed")
    return "it did not trade on both sessions, so no premium to compare"


def _cell_line(r, b: dict, by: str, rank=None, bucket: bool = True) -> str:
    """One strike-session: facts first, then the reading, how unusual, what became of it."""
    nm = "call" if r.side == "CE" else "put"
    today = pd.Timestamp(b["day"])
    when = "today" if r.trade_date == today else f"{r.trade_date:%a %d %b}"
    tp = _cell_tips(r, b, by)
    k = _k(r.K) + (" ◀" if r.K == r.center else "")
    s = f"**{when} · {k} · {nm} OI {r.d_oi:+,.0f}**"
    if _fin(r.d_px):
        s += " · " + _tip(f"premium {r.d_px:+,.2f}", tp.get("px", ""))
    if _fin(r.d_iv):
        s += " · " + _tip(f"IV {round(r.d_iv, 1) + 0.0:+.1f}", tp.get("iv", ""))
    if _fin(r.vol) and r.vol > 0:
        s += " · " + _tip(f"{r.vol:,.0f} traded", tp.get("vol", ""))
    if r.state in ob._NAMED:
        up = r.lean > 0
        word = (f'<span style="color:{_LEAN_COLOR[up]};font-weight:600">{"▲" if up else "▼"} '
                f'{_who(r.side, r.state)}</span>')
        s += " → " + _tip(word, tp.get("who", ""))
    else:
        s += f" → can't tell who: {_cant_tell(r, by)}"
    if _fin(r.ratio):
        floored = _fin(r.raw_typical) and r.raw_typical < r.typical
        # truncated, not rounded: 1.96 must not read '2.0×' under a 'none reaches 2×' heading
        s += (f" — {np.floor(r.ratio * 10) / 10:.1f}× the usual big move {_at(r.left)} "
              f"({b['expiry']:%d %b} expiry; usual {r.typical:,.0f}"
              + (f", a floor: the usual is only {r.raw_typical:,.0f}" if floored else "") + ")")
    else:
        s += (f" — no × ({b['expiry']:%d %b} expiry, {_stage(r.left)}: "
              f"{b.get('_nox') or 'too few earlier expiries at this stage'})")
    if _fin(r.share):
        s += f", {r.share:.1%} of the ladder's {nm} OI"
    notes = []
    tb = ob.taken_back(b["_states"], r.K, r.side, r.trade_date, r.d_oi, b["day"])
    if _back_note(tb):
        notes.append(_tip(_back_note(tb), _back_tip(tb, r.side)))
    if r.left == 0:
        notes.append("expiry day: closing — mostly settlement and roll" if r.d_oi < 0
                     else "expiry day: opened on the contract's last day")
    elif r.left <= 2 and r.d_oi < 0:
        notes.append("last sessions: part of the closing may be rollover")
    pe = b.get("prev_expiry")
    if pe is not None and r.d_oi > 0 and r.trade_date <= pd.Timestamp(pe):
        gap = sum(1 for d in b["_days"] if r.trade_date < d <= pd.Timestamp(pe))
        if gap <= 2:
            notes.append(f"roll days of the previous ({_dm(pe)} expiry) contract: part may be moved over from it")
    if r.after_gap:
        notes.append("no F&O file for the session before: premium change unknown")
    if notes:
        j = " · ".join(notes)
        s += (f' · <span style="color:{_NOTE_ORANGE}">{j}</span>' if 'class="oah"' in j else f" · :orange[{j}]")
    if bucket and isinstance(r.bucket, str):
        s += f" · :gray[{r.bucket}{'' if r.trade_date == today else ' that day'}]"
    if rank is not None:
        s = f'<span style="{_RANK_STYLE}">{rank} →</span> ' + s
    return s


def _pick(where, kind: str, key: str, label: str, opts: list, default, **kw):
    """A control whose remembered value may have left the options (another session, contract or
    ranking): forget it rather than let Streamlit error."""
    if st.session_state.get(key, default) not in opts:
        st.session_state.pop(key, None)
    if kind == "seg":
        return where.segmented_control(label, opts, default=default, key=key, **kw)
    return where.selectbox(label, opts, index=opts.index(default), key=key, **kw)


def _yards(b: dict, days: list) -> dict:
    if b["adjusted"]:
        return {}
    sm = b["summary"].set_index("trade_date")
    lefts = tuple(sorted({int(sm.at[d, "left"]) for d in days if d in sm.index}))
    return cached_stage_yards(b["day"], b["symbol"], b["inst"], b["kind"], lefts, b["gap"]) if lefts else {}


def _top_box(b: dict, s: pd.DataFrame, by: str, days: list, span: str, quiet: str | None = None) -> None:
    """Every strike-session of the window ranked: top 5/10/20/50, by × or by contracts, for the
    whole window, session by session, or one session; both sides, calls or puts."""
    c1, c2, c3, c4 = st.columns([2, 3, 2, 2.4])
    n = _pick(c1, "seg", "oa_top_n", "Show top", list(ob.RANK_TOP), 5) or 5
    rb = _pick(c2, "seg", "oa_top_by", "Rank by", list(ob.RANK_BY), "x", format_func=ob.RANK_BY.get,
               help="× = the OI change against the big moves (90% point) at the SAME stage — sessions "
                    "left to expiry — of the last 8 expiries: fair to a quiet session far from expiry. "
                    "Contracts = the raw OI change: the last sessions before expiry fill it.") or "x"
    side = _pick(c3, "seg", "oa_top_side", "Side", list(ob.RANK_SIDE), "both", format_func=ob.RANK_SIDE.get,
                 help="Calls or puts alone: the same ranking with the other side taken out. "
                      "1 = that side's top.") or "both"
    yards = _yards(b, days)
    no_x = rb == "x" and not yards
    if no_x:                                   # a split, or too few earlier expiries: × cannot be had
        rb = "oi"
    allr = ob.ranked_cells(s, b["summary"], yards, b["gap"], b["lot"], days, rb,
                           st.session_state.get("oa_band") or ob.BAND,
                           ob.RANK_MIN_LOTS[b["inst"]], b["missing"])
    if side != "both":
        allr = allr[allr["side"] == side].reset_index(drop=True)
    sm = b["summary"].set_index("trade_date")
    have = sorted(set(allr["trade_date"]), reverse=True)
    hsel = _pick(c4, "box", "oa_top_d", "Sessions", ["all", "each"] + have, "all",
                 format_func=lambda h: ("Whole window" if h == "all" else "Session by session" if h == "each"
                                        else f"{h:%a %d %b} · {_stage(sm.at[h, 'left'])}"))
    sw = {"both": "", "CE": "call ", "PE": "put "}[side]
    what = f"most unusual {sw}strike-sessions" if rb == "x" else f"biggest {sw}strike-sessions by contracts"
    head = "⚡ No unusual move today — " if quiet else "📊 "
    floor = ob.RANK_MIN_LOTS[b["inst"]]
    no_x_why = ("a split / bonus in the window" if b["adjusted"] else
                "too few earlier expiries of this kind at these stages")
    if allr.empty:
        st.markdown(f"**{head}nothing of {floor}+ contracts{' ' + sw.strip() if sw else ''} in {span}**")
        return
    b = {**b, "_states": s, "_days": sorted({*s["trade_date"].unique()}), "_nox": no_x_why if no_x else None}

    def show(rows: pd.DataFrame) -> None:
        # picked by rank, listed newest first like every list on the page; the number keeps the rank
        rows = rows.assign(rank=range(1, len(rows) + 1)).sort_values(["trade_date", "rank"], ascending=[False, True])
        for r in rows.itertuples():
            _tip_line(_cell_line(r, b, by, r.rank))

    if hsel == "all":
        rows = allr.head(n)
        title = f"the {len(rows)} {what} of {span}"
    elif hsel == "each":
        title = f"the {what}, top {n} in each session of {span}"
    else:
        rows = allr[allr["trade_date"] == hsel].head(n)
        title = f"the {len(rows)} {what} on {hsel:%a %d %b}"
    title += f" — {b['expiry']:%d %b} expiry contract"
    st.markdown(f"**{head}{title if quiet else title[0].upper() + title[1:]}**"
                + (f" · :gray[none today reaches {ob.ALERT_X:.0f}×]" if quiet else "")
                + (f" · :orange[no × here ({no_x_why}): ranked by contracts]" if no_x else ""))
    st.markdown(_TIP_CSS, unsafe_allow_html=True)
    if hsel == "each":
        for h in have:
            g = allr[allr["trade_date"] == h]
            st.markdown(f"**{'Today' if h == pd.Timestamp(b['day']) else format(h, '%a %d %b')} · "
                        f"{_stage(sm.at[h, 'left'])}** · :gray[top {min(n, len(g))} of {len(g)}]")
            show(g.head(n))
    else:
        show(rows)
        pool = allr if hsel == "all" else allr[allr["trade_date"] == hsel]
        if len(pool) > len(rows):
            st.caption(f":gray[{len(pool) - len(rows)} more ranked below these — pick a bigger top.]")
    if rb == "x":
        rule = (f"× ranks each strike-session against the 90% point of |OI change| on the 17-strike ladders "
                f"of the same stage (sessions left to expiry) in the last {ob.ALERT_EXPIRIES} {b['kind']} "
                "expiries, each on its own ladder around its own close — so the same size counts for more far "
                "from expiry than on the last days. A stage with too few earlier expiries is not ranked by ×. "
                f"The yardstick never goes under {floor} contracts (thin contracts). The yardsticks use "
                "every expiry before the session on screen."
                + (" A monthly stage counted in sessions lands on the previous contract's expiry or roll "
                   "days in some months: those sessions carry rollover." if b["kind"] == "monthly" else ""))
    else:
        rule = ("Ranked by the raw OI change in contracts; the × after it is still the stage measure. "
                "Activity grows toward expiry, so the last sessions fill this list.")
    st.caption((f"Listed for a quiet day: {quiet}. " if quiet else "")
               + "Newest first; the number before → is the rank, 1 = the top of the "
               + ("whole window" if hsel == "all" else "session") + " (ties go to the newer session)"
               + (f", among {ob.RANK_SIDE[side]} only" if side != "both" else "") + ". " + rule
               + f" Each session is judged on the strikes either side of its own close (◀ = the strike "
               f"nearest it; Best / Better / Good as that day); changes under {floor} contracts are not "
               "listed. The window follows 'Sessions' above. " + _WHO_NOTE)


def _alerts(b: dict, s: pd.DataFrame, by: str, al: pd.DataFrame, days: list, span: str) -> None:
    y = b["yard"]
    ok = y and (np.isfinite(y.get("CE", np.nan)) or np.isfinite(y.get("PE", np.nan)))
    left = int(b["summary"]["left"].iloc[-1])
    rule = (f"A strike-side is unusual when its OI change is ≥ {ob.ALERT_X:.0f}× the big moves (90th "
            f"percentile) at the SAME point — {_left(left)} — of the last {y.get('n', 0) if y else 0} {b['kind']} "
            f"expiries, and ≥ {ob.ALERT_MIN_SHARE:.0%} of that side's ladder OI.")
    if not ok:
        st.caption("⚡ Unusual moves are not judged here: too few past expiries of this kind, too "
                   "few strikes, or a split / bonus in the window.")
        with st.expander("📊 Rank every strike-session — top 5 / 10 / 20 / 50, by contracts"):
            _top_box(b, s, by, days, span)
        return
    if al.empty:
        with st.container(border=True):
            _top_box(b, s, by, days, span,
                     quiet=f"no strike-side today is ≥ {ob.ALERT_X:.0f}× the usual big move {_at(left)} "
                           f"and ≥ {ob.ALERT_MIN_SHARE:.0%} of its side's ladder OI, so nothing is flagged")
        return
    today = pd.Timestamp(b["day"])
    cells = ob.ranked_cells(s, b["summary"], {left: y}, b["gap"], b["lot"], [today], "oi",
                            st.session_state.get("oa_band") or ob.BAND, 0, b["missing"])
    rows = cells.merge(al[["K", "side"]], on=["K", "side"]).sort_values("ratio", ascending=False)
    bb = {**b, "_states": s, "_days": sorted({*s["trade_date"].unique()})}
    with st.container(border=True):
        st.markdown(f"**⚡ Unusual moves today — {len({*b['ladder'], *b['shown']})} strikes judged** ({len(rows)})")
        st.markdown(_TIP_CSS, unsafe_allow_html=True)
        lines = ["▪ " + _cell_line(r, bb, by) for r in rows.itertuples()]
        for ln in lines[:_ALERT_SHOW]:
            _tip_line(ln)
        if len(lines) > _ALERT_SHOW:
            with st.expander(f"{len(lines) - _ALERT_SHOW} more"):
                for ln in lines[_ALERT_SHOW:]:
                    _tip_line(ln)
        st.caption(rule + (" Last 25 sessions (to 30 Nov 2026): 0.7 a day on Nifty, 1.9 on Bank Nifty."
                           if b["symbol"] in ("NIFTY", "BANKNIFTY") else "")
                   + " Size is not direction: on Nifty a day with such a move was followed by a "
                     "SMALLER range (rank −0.12, t −3.9; Bank Nifty nothing). " + _WHO_NOTE)
    with st.expander("📊 Rank every strike-session — top 5 / 10 / 20 / 50, whole window or session by session"):
        _top_box(b, s, by, days, span)


_DOMINATES = 2.0      # one side's biggest move this many times the other's: that side sets the read


def _today_read(rec: dict, y: dict, lot, floor: float) -> str:
    """One line: what today's biggest call move and biggest put move say together, bullish /
    bearish / range, with each side's size against the usual big move at this stage. The
    standard OI reading of the SAME session; not a forecast."""
    now = {sd: rec[sd]["now"] for sd in ("CE", "PE") if rec.get(sd)}
    if not now:
        return ""
    size = float(lot or 1)
    x = {}
    for sd, r in now.items():
        u = (y or {}).get(sd, np.nan)
        x[sd] = r["a"] / max(u / size, floor) if u is not None and np.isfinite(u) else np.nan

    def side(sd):
        r, nm = now[sd], "calls" if sd == "CE" else "puts"
        emo = "🟢" if r["lean"] > 0 else "🔴" if r["lean"] < 0 else "⚪"
        xx = f", {np.floor(x[sd] * 10) / 10:.1f}× the usual" if np.isfinite(x[sd]) else ""
        return f"{nm} {emo} {_k(r['K'])} · {_who(sd, r['state'])} {r['d_oi']:+,.0f}{xx}"

    c, p = now.get("CE"), now.get("PE")
    lc = c["lean"] if c else 0
    lp = p["lean"] if p else 0
    why = ""
    if lc == 0 and lp == 0:
        v = "⚪ CAN'T TELL"
        why = "neither side's biggest move shows who did it (expiry day has no IV; or price and OI disagree)"
    elif lc == 0 or lp == 0:
        v = "🟢 BULLISH" if (lc or lp) > 0 else "🔴 BEARISH"
        why = f"only the {'calls' if lc else 'puts'} say anything; the {'puts' if lc else 'calls'} can't tell"
    elif np.sign(lc) == np.sign(lp):
        v = "🟢 BULLISH" if lc > 0 else "🔴 BEARISH"
        why = "both sides agree"
    else:
        big, small = ("CE", "PE") if c["a"] >= p["a"] else ("PE", "CE")
        ratio = now[big]["a"] / max(now[small]["a"], 1e-9)
        if ratio >= _DOMINATES:
            v = "🟢 BULLISH" if now[big]["lean"] > 0 else "🔴 BEARISH"
            why = (f"the sides disagree, but the {'calls' if big == 'CE' else 'puts'}' move is "
                   f"{np.floor(ratio * 10) / 10:.1f}× the {'puts' if big == 'CE' else 'calls'}', so it leads")
        elif c["state"] == "Short build-up" and p["state"] == "Short build-up":
            v = "⚪ RANGE"
            why = (f"writers on both sides: calls capping at {_k(c['K'])}, puts flooring at {_k(p['K'])}"
                   if c["K"] > p["K"] else "writers on both sides at about the same strike")
        elif c["state"] == "Long build-up" and p["state"] == "Long build-up":
            v = "⚪ BIG MOVE, EITHER WAY"
            why = "buyers on both sides: paying for a move, not a direction"
        else:
            v = "⚪ MIXED"
            why = "the sides disagree and neither is twice the other"
    weak = [sd for sd in now if np.isfinite(x[sd]) and x[sd] < 1]
    soft = (" :gray[— " + ("both moves are" if len(weak) == len(now) == 2 else
                            f"the {'call' if weak[0] == 'CE' else 'put'} move is") +
            " under the usual big move for this stage: a weak read]") if weak else ""
    return (f"**Today's read: {v}** — {why}.{soft}  \n" +
            " · ".join(side(sd) for sd in ("CE", "PE") if sd in now))


def _records(b: dict, s: pd.DataFrame) -> None:
    """🏆 Today's biggest move per side against the biggest at the SAME stage of the last 8
    expiries, then the cycle's own record (which clusters near expiry)."""
    y = b["yard"] or {}
    left = int(b["summary"]["left"].iloc[-1])
    rec = ob.stage_record(s, b["summary"], y, b["gap"], b["lot"], b["day"])
    stage = _stage(left)
    cyc = ob.cycle_records(s, b["summary"], b["gap"], b["cycle_start"], b["day"])
    cyc_txt = ""
    if cyc["sessions"] >= 2 and (cyc.get("CE") or cyc.get("PE")):
        parts = []
        for sd, nm in (("CE", "calls"), ("PE", "puts")):
            c = cyc.get(sd)
            if c:
                p = c["prev"]
                w = c["now"] if c["record"] else p
                tag = f"{_effect(int(w['lean']))[0]} {_who(sd, w['state'])}"
                parts.append(f"{nm} — today's {c['now']['d_oi']:+,.0f} ({tag}) is the cycle's biggest" if c["record"]
                             else f"{nm} — the cycle's biggest stands at {_dm(p['day'])} · {_k(p['K'])} "
                                  f"{p['d_oi']:+,.0f} ({tag})")
        cyc_txt = (f"**Since the cycle opened** ({cyc['start']:%a %d %b}, {cyc['sessions']} sessions): "
                   + "; ".join(parts) + ". :gray[Activity grows toward expiry, so cycle records cluster in "
                   "the last sessions.]")
    if not rec:
        st.caption(f"🏆 Biggest for this stage ({stage}): needs {4} earlier {b['kind']} expiries with this "
                   "stage in the archive" + (" and no split / bonus in the window" if b["adjusted"] else "") + ".")
        if cyc_txt:
            st.markdown(cyc_txt)
        return
    n, dates = y.get("n", 0), y.get("dates", [])
    wk = ", ".join(f"{d:%a %d %b}" for d in dates) if len(dates) <= 4 else \
        f"{dates[0]:%d %b} … {dates[-1]:%d %b}"
    hits = [sd for sd in ("CE", "PE") if rec.get(sd, {}).get("record")]
    with st.container(border=True):
        st.markdown(f"**🏆 Biggest for this stage — {b['expiry']:%d %b} contract, {stage} · against the same "
                    f"session of {n} earlier {b['kind']} expiries ({wk})** · 17 strikes nearest each session's close · "
                    + (f"{len(hits)} record{'s' if len(hits) > 1 else ''} today" if hits else "no record today"))
        read = _today_read(rec, y, b["lot"], ob.RANK_MIN_LOTS[b["inst"]])
        if read:
            st.markdown(read)
        parts = []
        for sd, nm in (("CE", "call"), ("PE", "put")):
            c = rec.get(sd)
            if not c:
                continue
            nw, p = c["now"], c["prev"]
            was = f"{p['day']:%a %d %b} · {_k(p['K'])} {nm}, {p['expiry']:%d %b} expiry"
            if c["record"]:
                note = (" · :orange[expiry day: closing — mostly settlement and roll]" if left == 0 and nw["d_oi"] < 0
                        else "")
                st.markdown(f"{_effect(nw['lean'])[0]} **{_k(nw['K'])} · {_who(sd, nw['state'])} {nw['d_oi']:+,.0f}** — "
                            f"biggest {nm} move {_at(left)} in {n + 1} expiries ({nw['a'] / max(p['a'], 1e-9):.1f}× the "
                            f"previous record {p['d_oi']:+,.0f}, {was}) · {_effect(nw['lean'])[2:]}{note}")
            else:
                parts.append(f"{nm}s **{p['d_oi']:+,.0f}** ({was}; today's biggest {_effect(nw['lean'])[0]} "
                             f"{nw['d_oi']:+,.0f} = "
                             f"{nw['a'] / max(p['a'], 1e-9):.1f}×)")
        if parts:
            st.markdown(("Nothing today beats the biggest move of the earlier expiries at this stage — "
                         if not hits else "Still standing at this stage — ") + " · ".join(parts) + ".")
        if cyc_txt:
            st.markdown(cyc_txt)
        st.caption(f"Each side's biggest single OI change today, on the 17 strikes nearest the close, set "
                   f"against the biggest on the session that stood at the same stage ({stage}) in each of the "
                   f"last {ob.ALERT_EXPIRIES} {b['kind']} expiries, each on its own 17 strikes near its own "
                   "close. Contracts at this contract's lot (the archive counts shares, so a lot change does "
                   f"not distort it). With {n} earlier expiries a record lands by chance on about 1 session in "
                   f"{n + 1} per side; measured Jun 2025 – Dec 2026 it came on 14% of Nifty, 8% of Bank Nifty "
                   "and 14% of Reliance sessions per side: common, not rare. Size is not direction. "
                   "Today's read is the standard OI reading of today's session (call writers in or put "
                   "buyers in = bearish; put writers in or call buyers in = bullish; writers on both sides "
                   "= range). It describes today, it does not call tomorrow: tested Jun 2025 – Dec 2026 on "
                   "458 bullish / bearish reads, it matched today's own close 92% of the time (Nifty 96%, "
                   "Bank Nifty 94%, Reliance 87%) but the next session's only 46%: a coin flip."
                   + (" A monthly stage counted in sessions lands on the previous contract's expiry or roll "
                      "days in some months: rollover can set the record." if b["kind"] == "monthly" else ""))


_DRV_STYLES = ("Candles", "Line")
_DRV_DOJI = 0.012      # a body thinner than this share of the strike's own range is drawn this thick
_DRV_W = 0.34          # half a candle's width, in sessions


def _drv_candles(nd: pd.DataFrame) -> pd.DataFrame:
    """Candle fields on the per-strike frame (eqbtst's driver candles, one per SESSION): open =
    where calls − puts stood at the previous session's close (y0), close = this session's.
    No wicks: the archive holds one OI figure per contract per session, so the swing inside the
    day is unknown — drawing one would invent it. A flat body keeps a thin visible thickness,
    sized on the strike's own range (each panel has its own scale). A session after a hole in
    the archive gets no body: the total across the hole is known, the path is not."""
    c = nd.copy()
    lo_b, hi_b = np.fmin(c["y0"], c["level"]), np.fmax(c["y0"], c["level"])
    g = c.assign(_lo=lo_b, _hi=hi_b).groupby("K")
    rng = (g["_hi"].transform("max") - g["_lo"].transform("min")).clip(lower=1.0)
    eps = rng * _DRV_DOJI / 2
    thin = (hi_b - lo_b) < 2 * eps
    mid = (lo_b + hi_b) / 2
    c["b_lo"] = np.where(thin, mid - eps, lo_b)
    c["b_hi"] = np.where(thin, mid + eps, hi_b)
    c["xa"], c["xb"] = c["x"] - _DRV_W, c["x"] + _DRV_W
    c["cand"] = c["effect"] != "gap"
    c["ohlc"] = [f"{_signed(o)} → {_signed(cl)}" for o, cl in zip(c["y0"], c["level"])]
    return c


def _signed(v) -> str:
    return ("−" if v < 0 else "+" if v > 0 else "") + _short(v)


_SPANS = ["cycle", 5, 10, 20, 40]
_IX_COLOR = "#e6d8a8"          # the underlying's line (eqbtst's IX_LINE_COLOR)


def _drv_price(b: dict, days: list) -> tuple:
    """({session: underlying close}, note) for the window, from the board's own session summary
    (the headline's number). A session where the board had to use the options' own level (no
    index close, or a series that did not match) is drawn with that level and named in the note;
    a session with no F&O file has no point (the line joins its neighbours)."""
    sm = b.get("summary")
    if sm is None or sm.empty:
        return {}, ""
    w = sm[sm["trade_date"].isin(days)]
    w = w[w["spot"].notna() & (w["spot"] > 0)]
    px = dict(zip(w["trade_date"], w["spot"].astype(float)))
    odd = w[w["spot_src"] != "index"]["trade_date"] if "spot_src" in w else []
    note = ""
    if len(odd):
        note = ("the options' own level stands in for the close on " +
                ", ".join(f"{pd.Timestamp(d):%d %b}" for d in odd))
    return px, note


def _drv_with_price_rows(nd: pd.DataFrame, px: dict, pos: dict, names: list) -> pd.DataFrame:
    """Every panel gets the whole price line: a strike listed (or empty) on some sessions of the
    window gets price-only rows there. They carry no OI level, so every OI layer drops them
    (Vega filters null y) and no label / candle filter passes them."""
    if not px or nd.empty:
        return nd
    have = set(zip(nd["K"], nd["trade_date"]))
    extra = [dict(K=K, strike=s, trade_date=d, x=pos[d], sess=names[pos[d]], ix=v, lab="", up=False,
                  cand=False, effect=None)
             for K, s in nd.groupby("K")["strike"].first().items()
             for d, v in px.items() if d in pos and (K, d) not in have]
    return pd.concat([nd, pd.DataFrame(extra)], ignore_index=True) if extra else nd


def _drv_cross(X, Y, tip: list, n: int) -> list:
    """Dashed crosshair on the session nearest the pointer, in EVERY strike's panel at once (the
    selection is on the session, so all panels show the same day, each at its own level, printed).
    An invisible wide point per session catches the pointer and carries the whole tooltip
    (eqbtst lesson: the nearest-point layer sits over the bodies). Every layer keeps the panel's
    x / y axis: a helper with axis=None erases it (DCM futures trap, 7 Dec 2026)."""
    sel = alt.selection_point(nearest=True, on="pointermove", encodings=["x"], empty=False,
                              clear="pointerout")
    rs = dict(color="#cfd5df", strokeDash=[3, 3], strokeWidth=1, opacity=0.9)
    t = dict(dy=-10, fontSize=12, fontWeight="bold", color="#ffffff")
    lbl = alt.Chart().transform_filter(sel).transform_calculate(
        xl="datum.sess + '  ' + (datum.level > 0 ? '+' : '') + format(datum.level, ',.0f')")
    # the printed value grows inward: from the right half of the panel it would run off the edge
    right = f"datum.x >= {max(n - 1, 1) * 0.6}"
    out = [alt.Chart().mark_point(opacity=0, size=700).encode(x=X, y=Y, tooltip=tip).add_params(sel),
           alt.Chart().mark_rule(**rs).encode(x=X).transform_filter(sel),
           alt.Chart().mark_rule(**rs).encode(y=Y).transform_filter(sel)]
    # each value twice: a dark outline first, so the white text reads over a green / red body
    for halo in (dict(stroke="#0e1117", strokeWidth=4, strokeJoin="round"), {}):
        out += [lbl.transform_filter(f"!({right})").mark_text(align="left", dx=8, **t, **halo)
                .encode(x=X, y=Y, text="xl:N"),
                lbl.transform_filter(right).mark_text(align="right", dx=-8, **t, **halo)
                .encode(x=X, y=Y, text="xl:N")]
    return out


def _span_days(b: dict, span) -> list:
    """The sessions a Sessions choice covers: every session of this contract in the archive up to
    the page's day (holes included, so a missing file shows as a gap), the last `span` of them or
    those since the previous expiry. Never empty while the contract has today."""
    days = sorted(d for d in {*b["chain"]["trade_date"], *b["missing"]} if d <= pd.Timestamp(b["day"]))
    pick = [d for d in days if d >= b["cycle_start"]] if span == "cycle" else days[-int(span):]
    return pick or days[-1:]


def _drv_span(where):
    """Sessions for the per-strike panels alone: follows the page's Sessions until changed here;
    changing the page's one again brings it back in step. Set through session state only (a keyed
    widget given default= as well makes Streamlit warn)."""
    page = st.session_state.get("oa_span", 10) or 10
    page = page if page in _SPANS else 10
    if st.session_state.get("_oa_drv_page") != page or st.session_state.get("oa_drv_span") not in _SPANS:
        st.session_state["oa_drv_span"] = page
    st.session_state["_oa_drv_page"] = page
    return where.segmented_control(
        "Sessions", _SPANS, key="oa_drv_span", format_func=lambda x: "this cycle" if x == "cycle" else f"last {x}",
        help="Starts as the page's Sessions and follows it when that changes; change it here to widen or "
             "narrow these panels alone (the grids above keep the page's). This cycle = the sessions since "
             "the previous expiry.") or page


def _drivers(b: dict, s: pd.DataFrame, ks: list, lab, flagged: set, h: dict, now, et=None, key=None) -> None:
    chg = h["spot"] - h["prev"]
    col = "green" if chg > 0 else "red" if chg < 0 else "gray"
    px = (f" · **{_name(b['symbol'])}** prev close **{_n(h['prev'], ',.2f')}** · open **{_n(now['open'], ',.2f')}** "
          f"· close :{col}[**{_n(h['spot'], ',.2f')}** ({_n(chg, '+,.2f')})]")
    st.markdown("**Each strike — calls − puts OI change, and who moved it**" + px)
    c1, c2, c3 = st.columns([1, 2.4, 2], vertical_alignment="bottom")
    if et is not None and key in st.session_state:
        # a third copy of the page's expiry picker, so the contract can be switched while reading the
        # panels; the page's own picker stays the one source (copied in before drawing, written back
        # on change), as with the copy above the PUTS grid
        k3 = key.replace("oa_exp_", "oa_exp3_", 1)
        st.session_state[k3] = st.session_state[key]
        _expiry_pick(c3, et, k3, key, "Expiry (changes the whole page)")
    style = _pick(c1, "seg", "oa_drv_style", "Chart", list(_DRV_STYLES), _DRV_STYLES[0],
                  help="Candles = one candle per session per strike, from where calls − puts stood at "
                       "the previous close to where it stands at this one (no wicks: the archive has "
                       "one OI figure per session). Line = the coloured line.") or _DRV_STYLES[0]
    candles = style == "Candles"
    span = _drv_span(c2)
    days = _span_days(b, span)
    if span != "cycle" and len(days) < int(span):
        st.caption(f"The {b['expiry']:%d %b} contract has only {len(days)} session{'s' if len(days) != 1 else ''} "
                   f"in the archive (since {days[0]:%d %b}): last {span} shows all of them.")
    if len(ks) > _PANELS and not st.toggle(
            f"Draw the per-strike panels for all {len(ks)} strikes (slow)", key="oa_panels"):
        ks = sorted(sorted(ks, key=lambda k: (abs(k - h["spot"]), k))[:_PANELS])
        st.caption(f"Panels: the {_PANELS} strikes nearest the close.")
    nd = ob.net_driver(s[s["K"].isin(ks) & s["trade_date"].isin(days)])
    if nd.empty:
        st.caption("No positions at these strikes in the sessions chosen.")
        return
    pos = {d: i for i, d in enumerate(days)}
    names = [f"{d:%d %b}" for d in days]
    nd["x"] = nd["trade_date"].map(pos)
    nd["strike"] = [lab(k) for k in nd["K"]]
    g = nd.groupby("K")
    nd["x0"] = g["x"].shift().fillna(nd["x"] - 1)
    nd["y0"] = g["level"].shift().fillna(0.0)
    a = nd["step"].abs()
    top = a.groupby(nd["K"]).transform("max")
    nd["effect"] = np.select([nd["x"] - nd["x0"] > 1, a < 0.10 * top, nd["lean"] > 0, nd["lean"] < 0],
                             ["gap", "small move", *_EFFECT[:2]], _EFFECT[2])
    nd["lab"] = ""
    for _, gk in nd[(a >= 0.25 * top) & (nd["code"] != "")].groupby("K"):
        picked = []
        for ix in gk["step"].abs().sort_values(ascending=False).index:
            if len(picked) < 3 and all(abs(nd.at[ix, "x"] - q) > 1 for q in picked):
                picked.append(nd.at[ix, "x"])
                nd.at[ix, "lab"] = f"{nd.at[ix, 'code']} {_short(nd.at[ix, 'drv'])}"
    last = nd["trade_date"] == pd.Timestamp(b["day"])
    for ix in nd.index[last]:
        sd = nd.at[ix, "code"][:1]
        if sd and (nd.at[ix, "K"], {"C": "CE", "P": "PE"}[sd]) in flagged:
            nd.at[ix, "lab"] = f"⚡{nd.at[ix, 'code']} {_short(nd.at[ix, 'drv'])}"
    nd["up"] = nd["step"] >= 0
    nd["sess"] = [names[i] for i in nd["x"]]
    px_by, px_note = _drv_price(b, days)
    nd["ix"] = nd["trade_date"].map(px_by)
    k = max(1, -(-len(days) // 9))
    ax = alt.Axis(values=list(range(len(days) - 1, -1, -k))[::-1], labelExpr=f"{names!r}[datum.value]",
                  labelFontSize=10, labelColor="#c9ced6", gridOpacity=0.12, labelAngle=0, labelOverlap=True)
    xs = alt.Scale(domain=[-1, len(days) - 0.5], nice=False)
    ys = alt.Scale(zero=False, nice=True, padding=20)
    tip = [alt.Tooltip("sess:N", title="session"), alt.Tooltip("strike:N"),
           alt.Tooltip("level:Q", title="calls − puts so far", format="+,.0f"),
           alt.Tooltip("step:Q", title="that session", format="+,.0f"),
           alt.Tooltip("dC:Q", title="calls' OI change", format="+,.0f"), alt.Tooltip("c_word:N", title="calls: who"),
           alt.Tooltip("dP:Q", title="puts' OI change", format="+,.0f"), alt.Tooltip("p_word:N", title="puts: who")]
    uname = _name(b["symbol"])
    pfmt = ",.0f" if px_by and max(px_by.values()) >= 1000 else ",.2f"
    if px_by:
        tip.insert(2, alt.Tooltip("ix:Q", title=f"{uname} close", format=pfmt))
    X = alt.X("x:Q", title=None, axis=ax, scale=xs)
    yax = alt.Axis(format="~s", labelFontSize=10, tickCount=6 if candles else alt.Undefined,
                   gridOpacity=0.12 if candles else alt.Undefined)
    Y = alt.Y("level:Q", title=None, scale=ys, axis=yax)
    col = alt.Color("effect:N", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
        domain=[*_EFFECT[:2], "small move", _EFFECT[2], "gap"],
        range=["#22b864", "#e04848", "#8a93a3", "#8a93a3", "#6b7280" if candles else "#4a505a"]))
    if candles:
        nd = _drv_candles(nd)
        tip.insert(3, alt.Tooltip("ohlc:N", title="candle open → close"))
        # every layer carries the same x / y axis: one with axis=None erases the panel's axis
        body_layers = [
            alt.Chart().transform_filter("!datum.cand").mark_rule(strokeWidth=2, strokeDash=[4, 4]).encode(
                x=alt.X("x0:Q", title=None, axis=ax, scale=xs), x2="x:Q",
                y=alt.Y("y0:Q", title=None, scale=ys, axis=yax), y2="level:Q", color=col, tooltip=tip),
            alt.Chart().transform_filter("datum.cand").mark_bar().encode(
                x=alt.X("xa:Q", title=None, axis=ax, scale=xs), x2="xb:Q",
                y=alt.Y("b_lo:Q", title=None, scale=ys, axis=yax), y2="b_hi:Q", color=col, tooltip=tip)]
    else:
        body_layers = [alt.Chart().mark_rule(strokeWidth=3, strokeCap="round").encode(
            x=alt.X("x0:Q", title=None, axis=ax, scale=xs), x2="x:Q",
            y=alt.Y("y0:Q", title=None, scale=ys, axis=yax), y2="level:Q", tooltip=tip, color=col)]
    txt = dict(fontSize=11, fontWeight="bold", color="#f2f4f7")
    has = alt.Chart().transform_filter("datum.lab != ''")
    core = alt.layer(
        alt.Chart().mark_rule(color="#555", strokeDash=[3, 3]).encode(y=alt.datum(0)), *body_layers,
        has.mark_circle(size=60, color="#f2f4f7", stroke="#0e1117", strokeWidth=1.5).encode(x=X, y=Y, tooltip=tip),
        has.transform_filter("datum.up").mark_text(dy=-13, **txt).encode(x=X, y=Y, text="lab:N"),
        has.transform_filter("!datum.up").mark_text(dy=15, **txt).encode(x=X, y=Y, text="lab:N"),
        *_drv_cross(X, Y, tip, len(days)))
    data = _drv_with_price_rows(nd, px_by, pos, names).drop(columns=["trade_date"])
    if px_by:
        # the underlying's close, under the candles on its own scale at the right (eqbtst's Index
        # F&O panels); straight session-to-session segments — nothing is known between closes
        ix_line = (alt.Chart().transform_filter("isValid(datum.ix) && datum.ix > 0")
                   .mark_line(color=_IX_COLOR, strokeWidth=1.3, opacity=0.6,
                              point=alt.OverlayMarkDef(size=10, color=_IX_COLOR, opacity=0.6))
                   .encode(x=X, order="x:Q",
                           y=alt.Y("ix:Q", title=None, scale=alt.Scale(zero=False, nice=True, padding=10),
                                   axis=alt.Axis(orient="right", format=pfmt, labelColor=_IX_COLOR,
                                                 labelFontSize=10, tickCount=5, grid=False))))
        inner = alt.layer(ix_line, core, data=data).resolve_scale(y="independent")
    else:
        inner = alt.layer(core, data=data)
    ch = inner.properties(width=455, height=230 if candles else 190).facet(
        facet=alt.Facet("strike:N", sort=[lab(q) for q in sorted(ks)], title=None,
                        header=alt.Header(labelFontSize=12, labelFontWeight="bold")),
        columns=2).resolve_scale(y="independent").resolve_axis(x="independent")
    # keyed by style: a new key = a fresh chart in the browser (eqbtst: the switch did not
    # repaint the old one, 6 Dec 2026)
    st.altair_chart(ch, width="content", key=f"oa_drv_{style}")
    if candles:
        st.caption(
            "**Candles: one per session per strike.** Each candle runs from where calls − puts stood "
            "at the previous session's close (open) to where it stands at this one (close); the first "
            "opens at 0, the start of the window. A candle rising = more calls added than puts that "
            "session, falling = more puts. **Colour is NOT up / down** — as on the line, it is what the "
            "session did to the underlying, both sides counted: 🟢 helps it up, 🔴 pushes it down, grey "
            "= a small move (under 10% of the strike's biggest). So a red candle rising = call writing; "
            "a green candle falling = put writing. **No wicks:** NSE's archive keeps one OI figure per "
            "contract per session, so how far it swung inside the day is not known — the live board "
            "(Equity BTST → Index F&O) has wicks from its intraday readings, this page cannot. A thin "
            "bar = the session barely moved it. Dashed = a session missing from the archive (total "
            "known, path not). Labels: who drove the biggest moves.")
    st.caption("The line = calls' OI change minus puts', added up over the sessions shown (above the "
               "dashed 0 = more calls added). Each piece is one session, coloured by what it did to "
               "the underlying, both sides counted. **A rise is not bullish by itself** — a red rise "
               "is call writing. Up to three big moves per strike are labelled: C/P = calls / puts, "
               "then B+ buyers in · W+ writers in · W− writers out · B− buyers out (PW+ 29k = put "
               "writers added 29,000). Each panel has its own scale."
               + (f" **Gold line, scale on the right = {uname}'s close each session** (the same in every panel, "
                  "on its own scale: where it sits against the OI says nothing about size; read the two "
                  "together — did the positions build into the move, or after it?)." if px_by else
                  f" No {uname} close for these sessions, so no price line.")
               + (f" ⚠ {px_note}." if px_note else ""))
    st.markdown("**Each strike — calls − puts OI change** (above 0 = more calls added)" + px)
    bars = alt.Chart().mark_bar(opacity=0.85).encode(
        x=alt.X("sess:O", title=None, sort=names, scale=alt.Scale(domain=names),
                axis=alt.Axis(labelAngle=0, labelFontSize=9, values=names[::-1][::max(1, -(-len(days) // 4))])),
        y=alt.Y("level:Q", title=None, axis=alt.Axis(format="~s", labelFontSize=9)),
        color=alt.condition("datum.level >= 0", alt.value(_CE), alt.value(_PE)), tooltip=tip)
    st.altair_chart(alt.layer(bars, alt.Chart().mark_rule(color="#888").encode(y=alt.datum(0)),
                              data=nd.drop(columns=["trade_date"])).properties(width=205, height=105).facet(
        facet=alt.Facet("strike:N", sort=[lab(q) for q in sorted(ks)], title=None,
                        header=alt.Header(labelFontSize=11, labelFontWeight="bold")),
        columns=4).resolve_scale(y="independent").resolve_axis(x="independent"), width="content")


# ── whole-ladder profile and history ────────────────────────────────────────────────────
def _profile(b: dict, s: pd.DataFrame) -> None:
    st.markdown(f"#### Where the open interest sits — {len(b['shown'])} strikes")
    what = st.segmented_control("Show", ["Open interest", "OI change today", "Volume today"],
                                default="Open interest", key="oa_prof") or "Open interest"
    col = {"Open interest": "oi", "OI change today": "d_oi", "Volume today": "vol"}[what]
    d = s[(s["trade_date"] == pd.Timestamp(b["day"])) & s["K"].isin(b["shown"])].copy()
    near = ob.pick_center(b["shown"], float(b["summary"]["spot"].iloc[-1]))
    lab = {k: _k(k) + (" ◀" if k == near else "") for k in b["shown"]}
    d["strike"], d["panel"] = d["K"].map(lab), d["side"].map({"CE": "Calls", "PE": "Puts"})
    d["v"] = d[col]
    ch = alt.Chart(d[["strike", "panel", "v", "word"]]).mark_bar().encode(
        x=alt.X("strike:N", sort=[lab[k] for k in b["shown"]], title=None, axis=alt.Axis(labelAngle=-35)),
        xOffset=alt.XOffset("panel:N", sort=["Calls", "Puts"]),
        y=alt.Y("v:Q", title="contracts", axis=alt.Axis(format="~s")),
        color=alt.Color("panel:N", title=None, scale=alt.Scale(domain=["Calls", "Puts"], range=[_CE, _PE]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=["strike:N", "panel:N", alt.Tooltip("v:Q", title=what, format="+,.0f" if col == "d_oi" else ",.0f"),
                 alt.Tooltip("word:N", title="who")])
    st.altair_chart(ch.properties(height=300), width="stretch")


def _trend(b: dict) -> None:
    m = b["summary"].tail(40)
    if len(m) < 2:
        return
    st.markdown("#### Through the sessions")
    nm = _name(b["symbol"])
    parts = [(f"{nm} close", "spot", ",.2f"), ("PCR", "pcr", ".2f"), ("ATM IV %", "atm_iv", ".1f"),
             ("Expected move (straddle)", "straddle", ",.1f"), ("Max pain", "max_pain", ",.0f")]
    cells = st.columns(3) + st.columns(3)
    for box, (title, col, fmt) in zip(cells, parts):
        d = m[["trade_date", col]].dropna()
        if len(d) < 2:
            continue
        v0, v1 = float(d[col].iloc[-2]), float(d[col].iloc[-1])
        box.caption(f"**{title}** · {format(v1, fmt)} now · {format(v1 - v0, '+' + fmt)} on the day")
        box.altair_chart(alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=18), color="#f5b041").encode(
            x=alt.X("trade_date:T", title=None, axis=alt.Axis(format="%d %b", tickCount=5)),
            y=alt.Y(f"{col}:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("trade_date:T", title="session", format="%a %d %b"),
                     alt.Tooltip(f"{col}:Q", title=title, format=fmt)]).properties(height=150), width="stretch")
    st.caption("The straddle and max pain shrink and drift by themselves as expiry nears; only a "
               "break from that path is news.")


# ── all stocks ──────────────────────────────────────────────────────────────────────────
def _open_stock() -> None:
    rows = st.session_state.get("oa_scan_tbl", {}).get("selection", {}).get("rows", [])
    syms = st.session_state.get("_oa_scan_syms", [])
    if rows and rows[0] < len(syms):
        st.session_state["oa_stock"] = syms[rows[0]]
        st.session_state["oa_view"] = "Stock options"


def _scan(day: date) -> None:
    d = cached_stock_option_scan(day)
    if d.empty:
        st.info(f"No stock options for {day:%d %b %Y}.")
        return
    st.markdown(f"#### Every F&O stock — {d.attrs['expiry']:%d %b %Y} expiry · {_left(d.attrs['left'])}")
    a, b, c = st.columns([1.6, 1.4, 1.2])
    sec = a.multiselect("Sector", sorted(d["Sector"].dropna().unique()), key="oa_scan_sec")
    sort = b.selectbox("Sort by", ["OI ₹ Cr", "Activity ×", "Call OI change %", "Put OI change %", "PCR",
                                   "Expected move %", "Bullish share %", "Day %"], key="oa_scan_sort")
    floor = c.number_input("Minimum OI, ₹ Cr", 0, 100000, 200, 100, key="oa_scan_min")
    v = d[(d["OI ₹ Cr"] >= floor) & (d["Sector"].isin(sec) if sec else True)]
    v = v.sort_values(sort, ascending=False, na_position="last").reset_index(drop=True)
    if v.empty:
        st.info("No stock matches these filters.")
        return
    st.session_state["_oa_scan_syms"] = v["Symbol"].tolist()
    cc = st.column_config
    num = {"Close": "%,.2f", "Day %": "%+.2f", "Expected move %": "±%.1f", "OI ₹ Cr": "%,.0f",
           "Call OI change %": "%+.1f", "Put OI change %": "%+.1f", "PCR": "%.2f", "PCR yesterday": "%.2f",
           "Activity ×": "%.1f", "Call wall": "%,.10g", "Put wall": "%,.10g", "Max pain": "%,.10g",
           "Volume": "%,.0f"}
    tip = {"Expected move %": "At-the-money straddle ÷ price, to expiry.",
           "OI ₹ Cr": "Call + put open interest × share price.",
           "Activity ×": "Today's total |OI change| ÷ the median of the 10 sessions before, this expiry. "
                         "Grows by itself toward expiry.",
           "PCR": "Put OI ÷ call OI, this expiry. For stocks a low PCR is normal (median near 0.6)."}
    cfg = {k: cc.NumberColumn(k, format=f, help=tip.get(k)) for k, f in num.items()}
    cfg["Bullish share %"] = cc.ProgressColumn(
        "Bullish share %", format="%.0f", min_value=0, max_value=100,
        help="Of the contracts whose side can be named, the share that helps the stock up. It mostly "
             "restates the day's price move.")
    st.dataframe(v, column_config=cfg, hide_index=True, width="stretch", height=640, key="oa_scan_tbl",
                 on_select=_open_stock, selection_mode="single-row")
    st.caption(f"{len(v)} of {len(d)} stocks. Click a row to open that stock's full board. Walls, PCR and "
               "OI changes describe positions; none of them has forecast a stock's next day in our tests.")


# ── expiries ────────────────────────────────────────────────────────────────────────────
def _expiries(day: date, uni: dict) -> None:
    if uni["index"]:
        sym = st.segmented_control("Index", uni["index"], default=uni["index"][0], key="oa_exp_idx",
                                   format_func=_name) or uni["index"][0]
        t = cached_option_expiry_table(day, sym, "OPTIDX")
        if t.empty:
            st.info(f"No open options for {_name(sym)}.")
        else:
            v = pd.DataFrame({
                "Expiry": [f"{e:%d %b %Y}" for e in t["expiry"]], "Kind": t["kind"],
                "Sessions left": [("" if k else "~") + str(int(n)) for n, k in zip(t["left"], t["left_known"])],
                "Call OI": t["call_oi"], "Put OI": t["put_oi"], "PCR": t["pcr"],
                "Call OI change": t["d_call"], "Put OI change": t["d_put"],
                "Call volume": t["call_vol"], "Put volume": t["put_vol"],
                "Future": t["fut"], "Future OI": t["fut_oi"], "Future OI change": t["fut_chg"]})
            cc = st.column_config
            cfg = {c: cc.NumberColumn(c, format="%,.0f") for c in ("Call OI", "Put OI", "Call volume",
                                                                    "Put volume", "Future OI")}
            cfg |= {c: cc.NumberColumn(c, format="%+,.0f") for c in ("Call OI change", "Put OI change",
                                                                     "Future OI change")}
            cfg["PCR"] = cc.NumberColumn("PCR", format="%.2f", help="Put OI ÷ call OI, every strike.")
            cfg["Future"] = cc.NumberColumn("Future", width="small", format="%,.2f", help="Today's close; blank when it did not trade.")
            st.dataframe(v, column_config=cfg, hide_index=True, width="stretch", height="content", placeholder="—")
            st.caption("OI here is in shares (expiries of one index can carry different lot sizes); volume "
                       "in contracts. '~' = beyond the holiday calendar on file, so holidays are not "
                       "counted. Index futures exist only for monthly expiries.")
    if st.toggle("Stock futures roll matrix (near / next / far month)", key="oa_roll"):
        from src.dashboard.views.fno_expiry import _render_stock_matrix
        _render_stock_matrix(day)
