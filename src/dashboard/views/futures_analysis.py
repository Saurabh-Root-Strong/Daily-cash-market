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

from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import futures_board as fb
from src.analytics import options_board as ob
from src.dashboard.cache.queries import (
    cached_fno_dates_available, cached_futures_board, cached_futures_universe,
    cached_stock_futures_scan,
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
        st.metric("Who", f"{_dot(n['lean'])} {_WORD[n['state']]}",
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
        line = f"**Roll:** {_left(left)} on the {t['expiry'].iloc[0]:%d %b} contract; {n['rolled']:.0%} of positions are already in later months"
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
        st.markdown(f"**In plain words** — {nm} futures after the close of {b['day']:%a %d %b %Y}"
                    + (f" · lot {b['lot']:,}" if b["lot"] else ""))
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
        _grid(b, h, days, blk, x)
        st.markdown(":green-background[ helps it UP ] &nbsp; :red-background[ pushes it DOWN ] &nbsp; "
                    ":gray-background[ no clear effect ]")
        st.caption("**Long build** (LB) = price up, OI up · **Short build** (SB) = price down, OI up · "
                   "**Covering** (SC) = shorts buying back · **Unwinding** (LU) = longs selling out. "
                   f"**roll** (r) = near month emptying while the next fills, within {fb.ROLL_SESSIONS} sessions of "
                   "expiry: no view in it. '·' = OI changed under 0.5%, '?' = price flat or the month did not trade "
                   "on both days. ALL MONTHS is the row to read; hover a cell for the numbers.")
        _oi_bars(h, x)
        _oi_level(b, days, blk, x)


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
    m = fb.month_states(b["months"], list(h["trade_date"]))
    rows = ["ALL MONTHS"]
    if len(m):
        m = m[(m["oi"] > 0) | (m["vol"] > 0)]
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


def _oi_bars(h: pd.DataFrame, x) -> None:
    d = h.dropna(subset=["d_oi"])
    if d.empty:
        return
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


def _oi_level(b: dict, days: list, blk: dict, x) -> None:
    m = b["months"]
    m = m[m["trade_date"].isin(days) & (m["oi"] > 0)].copy()
    if m.empty:
        return
    st.markdown("**Open contracts by month** — the roll is one colour handing over to the next")
    m["blk"], m["contract"] = m["trade_date"].map(blk), [f"{e:%d %b %Y}" for e in m["expiry"]]
    m["ord"] = m["expiry"].astype("int64")
    names = [f"{e:%d %b %Y}" for e in sorted(m["expiry"].unique())]
    pal = ["#2196F3", "#FF9800", "#9C27B0", "#26a69a", "#e91e63", "#9aa4b2", "#8bc34a", "#795548"]
    st.altair_chart(alt.Chart(m[["blk", "contract", "oi", "d_oi", "ord"]]).mark_bar().encode(
        x=x, y=alt.Y("oi:Q", title=None, axis=alt.Axis(format="~s", minExtent=_Y_W, maxExtent=_Y_W)),
        color=alt.Color("contract:N", title=None, sort=names, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
            domain=names, range=[pal[i % len(pal)] for i in range(len(names))])), order=alt.Order("ord:Q"),
        tooltip=[alt.Tooltip("blk:N", title="session"), "contract:N", alt.Tooltip("oi:Q", title="OI", format=",.0f"),
                 alt.Tooltip("d_oi:Q", title="change", format="+,.0f")]).properties(height=240), width="stretch")


# ── month table, roll, carry ────────────────────────────────────────────────────────────
def _months(b: dict) -> None:
    t = b["today"]
    t = t[(t["oi"] > 0) | (t["vol"] > 0)]
    if t.empty:
        return
    st.markdown("#### Month by month, today")
    v = pd.DataFrame({
        "Contract": [f"{e:%d %b %Y}" for e in t["expiry"]],
        "Sessions left": [("" if ob.sessions_known(e) else "~") + str(int(n)) for e, n in zip(t["expiry"], t["left"])],
        "Who": [f"{_dot(i)} {_WORD[s]}" for i, s in zip(t["lean"], t["state"])],
        "Close": t["px"], "Change": t["d_px"], "Change %": t["d_px_pct"], "Over spot": t["basis"],
        "OI": t["oi"], "OI change": t["d_oi"], "Share of OI %": 100 * t["share"], "Volume": t["vol"]})
    cc = st.column_config
    f = {"Close": "%,.2f", "Change": "%+,.2f", "Change %": "%+.2f", "Over spot": "%+,.2f", "OI": "%,.0f",
         "OI change": "%+,.0f", "Share of OI %": "%.1f", "Volume": "%,.0f"}
    tip = {"Close": "Blank when the month did not trade: its file price is an old one.",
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
