"""
Sector Performance page, top: the Commodity Market stance table, one row per canonical sector.

Numbers in the help text come from src/analytics/sector_stance.py (constants measured by
scripts/study_sector_stance.py). Nothing here is a recommendation: the trend rule earned nothing
sector by sector; pressure forecasts how long a label lasts; the 52-week-high flag is the one
measured direction (against the other sectors, not the market).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import cash_lean as cl
from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst
from src.analytics import stock_lists as sl
from src.dashboard.cache.queries import (
    cached_cash_next,
    cached_delivery_stance,
    cached_fno_latest,
    cached_sector_fno,
    cached_sector_fno_options,
    cached_sector_fno_stamp,
    cached_sector_stance_board,
    cached_sector_stance_latest,
    cached_sector_stance_panel,
    cached_sector_stance_replay,
    cached_stock_close,
    cached_stock_list,
    cached_stock_search,
    cached_stock_stance_then,
    cached_sub_stance_replay,
    cached_stock_stance_board,
    cached_sub_stance_board,
)
from src.dashboard.views import big_moves_box, sector_weekly_table
from src.dashboard.views import index_performance as ip      # its futures | options tags, one look on both pages

_TINT = {"▲ LONG": "background-color:#1f6f43;color:#fff", "▼ SHORT": "background-color:#7a2a2a;color:#fff"}
_REL_TINT = {"leading": "color:#4ade80", "lagging": "color:#f87171"}
_HI = "★ 52-week high"

_PB = sst.PRESS_STUDY["bands"]
_CS = sst.CHANGE_STUDY
_V = sst.VERDICT

_HELP = {
    "Sector": "The 24 canonical sectors (the same map as Sector Rotation). Rows run LONG first (strongest "
              "pressure on top), then SHORT, then FLAT. Each sector's price is BUILT from its stocks: each "
              "stock's adjusted daily return (splits, bonuses, demergers taken out), weighted by its median "
              "turnover over the 21 sessions before today (or over its last year, if that is smaller: a burst of "
              "trading does not make a small company lead its sector), no stock above 20% of the sector, stocks under "
              "₹1 Cr/day left out. Checked against NSE's own sector indices: daily correlation 0.83–0.97, same "
              "label 72–88% of days, opposite side 0.1–4%.",
    "Traded value ₹ Cr/day": "Median daily turnover of every stock in the sector over the last 21 sessions "
                             "(an expiry or block-deal spike does not set it).",
    "Master stance": "The commodity board's rule, unchanged: the sector's 21-session move, z-scored against its "
                    "own trailing year; beyond ±0.25σ it is LONG or SHORT, inside it FLAT. So it says better or worse than "
                    "the sector's own USUAL month: one SHORT in nine shows while price is slightly up. DESCRIPTION, NOT "
                    f"ADVICE: following it sector by sector 2018-26 earned +{_V['excess_10'][0]:.0f}%/yr over the "
                    f"same exposure at t +{_V['excess_10'][1]:.1f} (nothing), and swung from −23% to +34% a year. "
                    "The colour is the side, not a verdict.",
    "Stance held for": "Sessions the current label has stood, and the session it appeared. A LONG → FLAT → LONG "
                       "path is two runs. '>' = the run reaches the start of the record. Labels change about "
                       f"{_V['changes_per_yr']} times a year per sector; the median LONG or SHORT run is "
                       f"{_V['median_run']['long']} sessions, FLAT {_V['median_run']['flat']}.",
    "Pressure behind it": (
        "**Chance this stance is still the same 10 sessions from now**: how LONG the label lasts, not how "
        "far the sector moves.\n\n"
        "| Word | Pressure | Still the same 10 sessions later | Sessions it usually has left |\n"
        "|---|---|---|---|\n"
        f"| firm | 80% + | {_PB['firm'][1]*100:.0f} in 100 | about {_PB['firm'][2]} |\n"
        f"| holding | 65–80% | {_PB['holding'][1]*100:.0f} in 100 | about {_PB['holding'][2]} |\n"
        f"| fading | 50–65% | {_PB['fading'][1]*100:.0f} in 100 | about {_PB['fading'][2]} |\n"
        f"| near the flip | under 50% | {_PB['near the flip'][1]*100:.0f} in 100 | about {_PB['near the flip'][2]} |\n\n"
        "**Read it as plus or minus 5**: labels last longer in trending markets and end sooner in choppy ones. On average "
        "it said 62% and 66% held in 2020-23, but 65% and 60% held in 2024-26.\n\n"
        f"**Not a buy / sell signal**: firm labels did not move further (2018-26, unseen years, AUC "
        f"{sst.PRESS_STUDY['auc']:.2f})."),
    "Since the flip": "What the sector has done since the label appeared, signed by the side: 'working' = the "
                      "move went the stance's way. A record, not evidence about what comes next.",
    "What changed today": "Flags against the sector's own history. ★ 52-WEEK HIGH tested best, and is still weak: a "
                          f"sector closing at a 52-week high beat the other sectors by +{_CS['hi52_10'][0]:.2f}% "
                          f"over the next 10 sessions (t +{_CS['hi52_10'][1]:.1f}, {_CS['hi52_10'][2]:,} times, "
                          f"positive {_CS['hi52_years_pos']} years, 2019 the exception; +{_CS['hi52_net']:.2f}% "
                          "after a 0.2% round trip), but on NSE's own sector indices since 2013 the same flag gave only "
                          "+0.21% (t +1.3), which can be luck. Not a reason to buy. The rest are description: turnover, volatility, broad "
                          "rally / fall and delivery-share days told nothing about the next week's size or side.",
    "vs market": "The same rule on the sector's return MINUS the Nifty 500's: leading / in line / lagging, the "
                 "gap over 21 sessions in percentage points, and how long it has led or lagged. A leading sector "
                 f"kept a slight edge: leading minus lagging +{_V['lead_minus_lag_10'][0]:.2f}% over the next "
                 f"10 sessions (t +{_V['lead_minus_lag_10'][1]:.1f}), weaker at a month, negative in 2019, "
                 "before costs — and the label changes every ~4 sessions. The Nifty 500 leans to large caps: a "
                 "sector of mid and small caps lags it whenever small caps lag.",
    "Breadth": "Share of the sector's traded stocks whose own 21-session move is on the stance's side (FLAT: "
               "share rising). Low breadth under a strong stance = a few stocks carry it. Description: added "
               "nothing to Pressure when tested.",
    "Driven by": "The stock that added most to the sector's 21-session move in the stance's direction "
                 "(weight × return, session by session), in percentage points of the sector's move. 'without X' = the "
                 "same rule with that one stock taken out, shown when the label would change, or when one stock made "
                 "half the move or more.",
    "21-session move": "Sum of the sector's daily returns over the last 21 sessions — the stance's raw input.",
    "Signal strength": "The same move in standard deviations of the sector's own last year. ±0.25σ is the FLAT "
                       "band.",
    "Stocks": "Stocks that counted in the sector's move today (traded, ₹1 Cr/day or more). Under 5 = thin basket.",
}


_SS = sst.SUB_STUDY
_SUB_HELP = {
    "Subsector": "The sector's business lines: the researched SEGMENT where one exists (pharma → API, CDMO / "
                 "CRDMO, US generics, branded India …; auto components; civil construction; specialty chemicals), "
                 "else NSE's basic industry. Each built from its stocks exactly like the sector (adjusted returns, "
                 "trailing-turnover weights, 20% cap, ₹1 Cr/day floor). Same order: LONG by pressure, SHORT, FLAT. "
                 "Membership is today's map applied to the past.",
    "Traded value ₹ Cr/day": _HELP["Traded value ₹ Cr/day"],
    "Master stance": "The same rule as the sector row, on the subsector's own price. Description, not advice.",
    "Stance held for": _HELP["Stance held for"],
    "Pressure behind it": (
        _HELP["Pressure behind it"].split("**Not a buy")[0]
        + f"Re-measured on subsectors (own fit, unseen years): AUC {_SS['auc_3plus']:.2f} on 3+ stock baskets, "
          f"{_SS['auc_single']:.2f} on single stocks, the bands hold within 3 points. Not a buy / sell signal."),
    "Since the flip": _HELP["Since the flip"],
    "What changed today": "Flags against the subsector's own history. Breadth words need 5+ stocks. A 52-week "
                          "high here is description: against the sector's other subsectors it was followed by "
                          f"+{_SS['hi52_10'][0]:.2f}% over 10 sessions (t +{_SS['hi52_10'][1]:.1f}) — the sector-level "
                          "★ result does not carry down a level.",
    "vs sector": "The same rule on the subsector's return MINUS its own sector's: which business line has been "
                 "leading or dragging the sector, by how many percentage points over 21 sessions, and for how long. "
                 "A RECORD, NOT A FORECAST: a subsector leading its sector, minus one lagging it, did "
                 f"{_SS['lead_lag_10'][0]:+.2f}% over the next 10 sessions (t {_SS['lead_lag_10'][1]:+.1f}).",
    "Breadth": _HELP["Breadth"] + " Under 3 stocks it is not a share: the names are listed instead.",
    "Driven by": _HELP["Driven by"].split(" 'without X'")[0],
    "21-session move": _HELP["21-session move"],
    "Signal strength": _HELP["Signal strength"],
    "Stocks": "Stocks that counted today (traded, ₹1 Cr/day or more); for 1-3 stocks, their names. A single-stock "
              "subsector IS that stock.",
}

_K = sst.STOCK_STUDY
_STK_HELP = {
    "Stock": "Every stock of the subsector that printed this session -- the illiquid ones too (under ₹1 Cr/day: "
             "they do not count in the subsector's move, listed after the liquid ones). Same order: LONG by "
             "pressure, SHORT, FLAT, then stocks too new for a reading. Today's symbol; renames are chained.",
    "Price now": "The stock's closing price on this board's session (NSE cash file, EQ series).",
    "Stance price": "The closing price on the session the CURRENT label appeared (the date in 'Stance held "
                    "for | pressure') -- the price the stance was given at, read after that day's close. If a split, bonus "
                    "or demerger came after it, the price is put on TODAY's share basis so it compares with Price "
                    "now ('adj.', the printed price beside it). 'Since the flip' = Price now / Stance price − 1. "
                    "'≤' = the run reaches the start of the record: the first price on file.",
    "Traded value ₹ Cr/day": "The stock's median daily turnover over the last 21 sessions.",
    "Master stance": "The same rule as the sector, on the stock's own adjusted price (splits, bonuses, demergers "
                    "taken out): 21-session move z-scored against its own year, ±0.25σ FLAT band. A RECORD: at "
                    f"stock level the direction REVERSED -- LONG stocks then lagged SHORT ones of the same subsector "
                    f"by {_K['own_10'][0]:.2f}% over 10 sessions (t {_K['own_10'][1]:+.1f}). LONG is not a buy.",
    "Stance held for": "Sessions the current label has stood, and the session it appeared. '>' = the run reaches the "
                       "start of the record.",
    "Pressure behind it": (
        _HELP["Pressure behind it"].split("**Not a buy")[0]
        + f"Measured on single stocks, unseen years 2020-26: AUC {_K['auc']:.2f}, 'firm' {_K['firm'][0]:.0%} said → "
          f"{_K['firm'][1]:.0%} held. It says how long the label lasts, not which way the stock goes next."),
    "Since the flip": "What the stock has done since the label appeared, signed by the side: 'working' = the move "
                      "went the stance's way.",
    "What changed today": "Flags against the stock's own history: a flip, 52-week high / low (description: against "
                          f"its subsector peers it was followed by +{_K['hi52_10'][0]:.2f}% over 10 sessions, t "
                          f"+{_K['hi52_10'][1]:.1f} -- nothing), turnover and delivery spikes, volatility, illiquid, "
                          "new listing.",
    "vs peers": "The same rule on the stock's return MINUS its peers' -- the OTHER stocks of its subsector, capped "
                "weights, the stock itself left out (a subsector with no other traded stock: its sector, marked). "
                "ahead / in line / behind, the gap over 21 sessions in percentage points, and for how long. "
                "MEASURED TO REVERSE: a stock ahead of its peers, minus one behind them, did "
                f"{_K['lead_5'][0]:+.2f}% over the next 5 sessions (t {_K['lead_5'][1]:+.1f}), {_K['lead_10'][0]:+.2f}% "
                f"over 10, negative {_K['years_neg']} years, also in ₹50 Cr/day+ stocks -- small, under a delivery "
                "round trip, but a stock that ran ahead has tended to give some back. No colour on purpose.",
    "Weight in subsector": "Its share of the subsector's move today: trailing turnover weight (21 sessions or the year, the smaller), capped at 20%. 'not "
                           "counted' = under ₹1 Cr/day or no readable return today.",
    "Today": "The stock's adjusted return this session.",
    "21-session move": "Sum of the stock's daily returns over the last 21 sessions — the stance's raw input.",
    "Delivery %": "Share of today's traded value that went to delivery.",
    "Signal strength": "The 21-session move in standard deviations of the stock's own last year.",
}

HP = "Stance held for | pressure"


def _join_help(h: dict) -> dict:
    """Held-for and pressure share one column, in held-for's place: '5 sessions · since 16 Dec | 66%'."""
    both = (f"**Left of | :** {h['Stance held for']}\n\n**Right of | :** {h['Pressure behind it']}\n\n"
            "No percentage = a FLAT label, or too few readings.")
    return {(HP if k == "Stance held for" else k): (both if k == "Stance held for" else v)
            for k, v in h.items() if k != "Pressure behind it"}


_HELP, _SUB_HELP, _STK_HELP = _join_help(_HELP), _join_help(_SUB_HELP), _join_help(_STK_HELP)


NEAR, NEXT = "Near futures | options | pressure", "Next futures | options | pressure"
_FNO_HELP = (
    "**Futures | options | pressure**, read on this row's OWN stocks that have F&O that day (each one a member "
    "of the sector here; not a copy of the F&O sectors tab, whose NSE indices hold other names).\n\n"
    "**Futures:** the trend rule on those stocks' futures returns for that month, with the same weights as Master "
    "stance. **Options:** their 'Positions say' over the last 5 sessions, same weights: ≥ +15% net ▲ LONG, "
    "≤ −15% ▼ SHORT, between ■ FLAT; · QUIET = too few of them traded enough to read.\n\n"
    "**Pressure:** the chance the FUTURES label is still the same 10 sessions from now, from the model the F&O sectors tab "
    "uses, scored on this row's own stocks (so it can differ from a similar NSE index there). It says how long the "
    "label lasts, not where price goes. Checked 2023-26 on these sectors: 40% shown → 40 in 100 held, 58% → 57, 72% → 71, "
    "86% → 88. No percentage = futures ■ FLAT, or too few readings. Options have no percentage "
    "of their own.\n\n"
    "**— :** fewer than 2 of the row's stocks have F&O, or too little history. A stock new to F&O uses its cash returns for the time before. A month that settled at this close "
    "is gone: near is the one after it.\n\n"
    "**Description, not a call.** Futures mostly repeat Master stance (2023-26: same label 78% of dates, opposite "
    "side 3%). Options mostly repeat the sector's last 5 sessions (rank correlation 0.69) and did not call the next "
    "1, 2 or 5: LONG sectors did no better than SHORT ones, also where futures and options agreed (68 dates).")
_FNO_STK_HELP = ("**Futures | options | pressure** of this stock's month, exactly as on Index Performance: the "
                 "trend rule on its future, its options' 'Positions say' over 5 sessions, and the chance the FUTURES label is still "
                 "the same 10 sessions from now (none on ■ FLAT). '— no futures' = not in "
                 "F&O that day. Description, not a call.")
for _h, _x in ((_HELP, _FNO_HELP), (_SUB_HELP, _FNO_HELP + "\n\nA single-stock subsector shows that stock's own "
                                    "reading."), (_STK_HELP, _FNO_STK_HELP)):
    _h[NEAR], _h[NEXT] = _x, "As for near, on the next month's contracts."


def _nd_help(level: str, own: str, direction: str) -> str:
    return (
        f"**The Master stance rule on the last 5 sessions instead of 21**: {own} 5-session cash-market move against the "
        "usual size of its 5-session moves over the past year. Beyond ±0.25σ up = ▲ LONG, down = ▼ SHORT; inside = "
        "■ FLAT. Futures and options are not in it: they have their own two columns.\n\n"
        "**Right of | :** pressure, over 2 sessions: the chance the SAME side still shows 2 sessions from now.\n\n"
        "| Shown | Still the same side 2 sessions later |\n|---|---|\n"
        + "".join(f"| {a} | {b} in 100 |\n" for a, b in zip(cl.STUDY["edges"], cl.STUDY["bands"][level]))
        + f"\n**Not a price forecast.** {direction}\n\n"
        "Opposite to Master stance = the last week went against the month. — = under about 6 months of history.")


_HELP[ip.ND] = _nd_help(
    "sector", "the sector's", "Tested 2018-26: LONG sectors beat SHORT ones by 0.12% over the next 2 sessions (t +2.7), "
    "under trading costs. Where Master stance agrees, by 0.15% the next session (t +4.1), but two thirds of that is gone at the "
    "next open and the rest is under trading costs.")
_SUB_HELP[ip.ND] = _nd_help(
    "sub", "the subsector's", "Tested 2018-26 against its own sector: LONG minus SHORT +0.03% over the next 2 sessions "
    "(t +1.2, nothing).")
_STK_HELP[ip.ND] = _nd_help(
    "stock", "the stock's own", "Tested 2018-26, single stocks tend to give a little back: LONG ones did 0.09% WORSE than "
    "SHORT ones over the next 2 sessions (t −3.3). Under costs, but LONG here is not a buy.")


DLV = ip.DLV
_DLV_BASKET = ("Tested 2018-26: LONG ones beat SHORT ones by about {} over the next 10 sessions, but the same rule WITHOUT delivery "
               "did as well: the price move does that, not the delivery.")
for _h, _lv, _x in ((_HELP, "sector", _DLV_BASKET.format("0.3–0.4%")), (_SUB_HELP, "sub", _DLV_BASKET.format("0.3–0.4%")),
                    (_STK_HELP, "stock", "Tested 2018-26 on single stocks: LONG and SHORT ones did the same over the next 10 "
                                         "sessions.")):
    _h[DLV] = ip.dlv_help(_lv, _x)


def _fno(day: date) -> dict:
    """The F&O blocks' futures read for `day`; {} (columns left out) when there is none. Never breaks the page."""
    fl, latest = cached_fno_latest(), cached_sector_stance_latest()
    if fl is None or latest is None or day > fl or pd.Timestamp(day) < sf.FIRST:
        return {}
    try:
        return cached_sector_fno(day, latest, fl, cached_sector_fno_stamp(latest, fl))
    except Exception as e:                                              # noqa: BLE001 - the cash table stands
        return {"_err": type(e).__name__}


def _fno_pos(day: date, f: dict) -> dict:
    """Every F&O stock's options for the day's near and next month (one read, shared by all levels)."""
    es = tuple(sorted({pd.Timestamp(e).date() for e in f["exp"].values()}))
    try:
        fl, fut = cached_fno_latest(), f["fut"]
        got = cached_sector_fno_options(day, fl, tuple(sorted(fut.values())), es,
                                        cached_sector_fno_stamp(cached_sector_stance_latest(), fl))
        page = {n: s for s, n in fut.items()}                 # back under the page's names
        return {**{(page[n], e): v for (n, e), v in got.items()}, "_day": day}
    except Exception as e:                                              # noqa: BLE001 - the futures blocks stand
        return {"_day": day, "_err": type(e).__name__}


def _with_next(t: pd.DataFrame, level: str, day: date, sector: str = "", sub: str = "") -> pd.DataFrame:
    """`t` with the 5-session cash read and the delivery stance of each row. Never breaks the page: unread = '—', the caller's note says why."""
    if t is None or t.empty:
        return t
    try:
        got = cached_cash_next(day, cached_sector_stance_latest(), level, sector, sub)
    except Exception as e:                                              # noqa: BLE001 - the other columns stand
        st.caption(f":orange[⚠ Next 1–2 days not read ({type(e).__name__}): the other columns stand]")
        got = {}
    try:
        dlv = cached_delivery_stance(day, cached_sector_stance_latest(), level, sector, sub)
    except Exception as e:                                              # noqa: BLE001 - the other columns stand
        st.caption(f":orange[⚠ Delivery stance not read ({type(e).__name__}): the other columns stand]")
        dlv = {}
    keys = t["sector"].astype(str)
    return t.assign(_nd=[ip._next_cell(got.get(k)) for k in keys], _dlv=[ip._next_cell(dlv.get(k)) for k in keys])


def _with_fno(t: pd.DataFrame, level: str, day: date, sector: str | None = None, wait: bool = True) -> pd.DataFrame:
    """`t` with its near / next futures | options | pressure tags. wait=False: futures only, options as '…'."""
    f = _fno(day)
    if not f.get("exp") or t is None or t.empty:
        return t
    pos = _fno_pos(day, f) if wait else None
    names = t["name"] if level == "sub" else t["sector"]
    got = [_fno_tags(f, pos, level, name, sector) for name in names.astype(str)]
    return t.assign(_fnear=[x["near"] for x in got], _fnext=[x["next"] for x in got])


def _fno_tags(f: dict, pos: dict | None, level: str, name: str, sector: str | None = None) -> dict:
    """{"near" / "next": futures | options | pressure tags} of one row from a day's futures read `f` ({} = none that
    day) and options `pos` (None = not read yet)."""
    if not f:
        return {s: ip._fo_tags("—", "—") for s in ("near", "next")}
    r = {} if level == "stock" else f[level].get((sector, name) if level == "sub" else name) or {}
    mem, cells = r.get("members") or {}, {}
    # a row that IS one stock (level stock, or a one-stock subsector) shows that stock's own months
    one = name if level == "stock" else next(iter(mem)) if level == "sub" and r.get("single") else None
    for slot in ("near", "next"):
        if one is not None:
            stance, exp = f["stock"].get((one, slot), (None, None))
            press = (f.get("press") or {}).get((one, slot))
            fut = ip._chip(stance) if stance else "— no futures"
            opt = ip._opt_word(pos, one, exp, fut)
        else:
            fut, exp, press = ip._chip(r.get(slot)), f["exp"].get(slot), r.get(f"{slot}_press")
            m = tuple(s for s in mem if (s, slot) in f["stock"])
            opt = ("—" if len(m) < sf.MIN_STOCKS else "…" if pos is None
                   else ip._bucket_opt_label(pos, m, exp, {s: mem[s] for s in m}))
        press = ip._num(press)
        cells[slot] = ip._fo_tags(fut, opt) + ([f"P{press:.0%}"] if np.isfinite(press) else [])
    return cells


def _fno_note(day: date, t: pd.DataFrame) -> list:
    """What the reader must know about the F&O blocks of the sector table on this session."""
    f = _fno(day)
    if f.get("_err"):
        return [f"futures and options not read ({f['_err']}): the cash columns stand"]
    if not f:
        return ([f"no futures | options columns: the F&O file for {day:%d %b %Y} is not in yet"]
                if pd.Timestamp(day) >= sf.FIRST else
                ["no futures | options columns: the F&O record starts 03 Jan 2022"])
    out, k = [], {s: len((f["sector"].get(s) or {}).get("members") or {}) for s in t["sector"].astype(str)}
    if "stance" in t:
        near = {s: (f["sector"].get(s) or {}).get("near") for s in k}
        odd = [f"{s} (futures cover {f['cover'][s]:.0%} of its weight)" for s, m in zip(t["sector"].astype(str), t["stance"].astype(str))
               if {m, near[s]} == {"long", "short"} and s in (f.get("cover") or {})]
        if odd:
            out.append("near futures say the opposite of Master stance, which also reads stocks without futures: " + ", ".join(odd))
    thin = [f"{s} ({n})" for s, n in k.items() if sf.MIN_STOCKS <= n < sf.THIN_STOCKS]
    none = [f"{s} ({n})" for s, n in k.items() if n < sf.MIN_STOCKS]
    if thin:
        out.append("futures | options rest on 2-3 stocks: " + ", ".join(thin))
    if none:
        out.append("too few F&O stocks to read: " + ", ".join(none))
    new = [s for s in k if (f["sector"].get(s) or {}).get("near") == "no data"]
    if new:
        out.append("no futures stance yet, too little price history: " + ", ".join(new))
    if f.get("lost"):
        out.append("F&O stocks with no sector on this page (merged, or not in the sector master): " + ", ".join(f["lost"]))
    err = _fno_pos(day, f).get("_err")
    if err:
        out.append(f"options not read ({err}): the futures blocks stand")
    return out


def _stock_cells(r) -> dict:
    c = _cells(r, "stock")
    rel = {"long": "ahead", "short": "behind", "flat": "in line"}.get(r.rstance, "—")
    if r.rstance != "no data" and np.isfinite(r.rmom):
        rel += f" · {r.rmom * 100:+.1f} pts · {r.r_sessions} session{'s' if r.r_sessions != 1 else ''}"
    if r.bench == "sector":
        rel += " · vs sector"
    flags = [x for x in c["What changed today"].split(" · ") if x != "nothing unusual"]
    flags = [x for x in flags if x != "single stock" and not x.startswith("thin basket")]
    if not r.liquid:
        flags.append(f"illiquid (₹{r.w0:.1f} Cr/day): not counted in the subsector" if np.isfinite(r.w0)
                     else "new, or back after a long break: not counted in the subsector yet")
    if r.stance == "no data":
        flags.append(f"listed {r.listed} sessions: a stance needs {sst.Z_MIN}")
    w = r.w_sub
    wt = ("not counted" if not np.isfinite(w) or w <= 0 else
          f"{w:.0%} (cap)" if abs(w - sst.W_CAP) < 1e-6 else f"{w:.0%}" if w >= 0.1 else f"{w:.1%}")
    tv = r.turn_cr
    pn, pf, praw = r.px_now, r.px_flip, r.px_flip_raw
    now = f"₹{pn:,.2f}" if np.isfinite(pn) else "—"
    if r.stance == "no data" or not np.isfinite(pf):
        sp = "—"
    else:
        sp = ("≤ " if r.censored else "") + f"₹{pf:,.2f}"
        if np.isfinite(praw) and abs(praw / pf - 1) > 0.005:
            sp += f" (adj.; printed ₹{praw:,.2f})"
    return {"Stock": r.sector, "Price now": now, "Stance price": sp,
            "Traded value ₹ Cr/day": f"₹{tv:,.1f} Cr" if tv < 10 else f"₹{tv:,.0f} Cr",
            "Master stance": c["Master stance"], HP: c[HP], "Since the flip": c["Since the flip"],
            "What changed today": " · ".join(flags) if flags else "nothing unusual",
            "vs peers": rel, "Weight in subsector": wt,
            "Today": f"{r.ret1 * 100:+.1f}%" if np.isfinite(r.ret1) else "—",
            "21-session move": c["21-session move"],
            "Delivery %": f"{r.deliv_today:.0%}" if np.isfinite(r.deliv_today) else "—",
            "Signal strength": c["Signal strength"]}


def _without(r) -> str:
    """' · without CUPID −6.0%, still ▼ SHORT' when one stock decides a LONG / SHORT label or made half its move."""
    who = getattr(r, "alone", None)
    if not isinstance(who, str) or r.stance not in ("long", "short"):
        return ""
    lab = sst.STANCE_CHIP.get(r.alone_label, "—")
    return f" · without {who} {r.alone_mom * 100:+.1f}%, {'' if r.alone_flips else 'still '}{lab}"


def _alone_note(t: pd.DataFrame) -> list:
    """The LONG / SHORT sectors whose label, or most of whose move, is one stock."""
    if "alone" not in t:
        return []
    x = [r for r in t.itertuples() if isinstance(r.alone, str) and r.stance in ("long", "short")]
    turn = [f"{r.sector} ({r.alone}: {sst.STANCE_CHIP.get(r.alone_label, '—')} without it)" for r in x if r.alone_flips]
    half = [f"{r.sector} ({r.alone} {r.alone_pts * 100:+.1f} of {r.mom * 100:+.1f} points)" for r in x if not r.alone_flips]
    return (["the label rests on one stock: " + ", ".join(turn)] if turn else []) + (
        ["one stock made half the move or more: " + ", ".join(half)] if half else [])


def _cells(r, level: str = "sector") -> dict:
    sub = level in ("sub", "stock")
    stance = sst.STANCE_CHIP.get(r.stance, "—")
    if r.stance == "no data":
        held = "—"
    else:
        held = (f"{'>' if r.censored else ''}{r.sessions} session{'s' if r.sessions != 1 else ''}"
                f" · since {pd.Timestamp(r.flip):%d %b}")
    if r.stance in ("long", "short") and np.isfinite(r.pressure):
        held += f" | {r.pressure:.0%}"           # the number only: the bands are in the column help
    if r.stance == "no data":
        since = "—"
    elif r.sessions <= 1:
        since = "too new to say"
    elif r.stance == "flat":
        since = f"{r.since * 100:+.1f}% · no side"
    else:
        w = r.worked
        since = f"{r.since * 100:+.1f}% · {'working' if w > 5e-4 else 'against' if w < -5e-4 else 'flat so far'}"
    hi = "52-week high" if sub else _HI
    flags = [(hi if f == "sector at a 52-week high" else f.replace("sector at", "at")) for f in r.changed]
    if r.thin:
        flags.append("single stock" if r.n_med < 1.5 else f"thin basket ({r.n} stocks)")
    if r.n == 0:
        flags.append("no stock traded ₹1 Cr today")
    changed = " · ".join(flags) if flags else "nothing unusual"
    rel = sst.REL_CHIP.get(r.rstance, "—")
    if r.rstance != "no data" and np.isfinite(r.rmom):
        rel += f" · {r.rmom * 100:+.1f} pts · {r.r_sessions} session{'s' if r.r_sessions != 1 else ''}"
    mem = list(r.members) if isinstance(r.members, (list, tuple, np.ndarray)) else []
    if not np.isfinite(r.breadth):
        brd = "—"
    elif r.n < 3:
        brd = "—"
    elif r.stance == "short":
        brd = f"{1 - r.breadth:.0%} of {r.n} falling"
    else:
        brd = f"{r.breadth:.0%} of {r.n} rising"
    if r.stance == "short" or (r.stance not in ("long", "short") and abs(r.lag_pts) > abs(r.lead_pts)):
        sym, pts = r.lag, r.lag_pts
    else:
        sym, pts = r.lead, r.lead_pts
    if r.n == 1 and mem:
        drv = "the stock itself"
    else:
        drv = (f"{sym} {pts * 100:+.1f} of {r.mom * 100:+.1f} pts"
               if sym and np.isfinite(pts) and np.isfinite(r.mom) else "—") + _without(r)
    stocks = f"{r.n} · {', '.join(mem)}" if 0 < r.n <= 3 and mem else str(r.n)
    name = r.name if sub else r.sector
    if sub and r.thin and mem:               # a 1-2 stock row IS those stocks: say so in the name
        name += f" · {mem[0]} only" if len(mem) == 1 else f" · {' + '.join(mem)}"
    return {("Subsector" if sub else "Sector"): name,
            "Traded value ₹ Cr/day": f"₹{r.turn_cr:,.0f} Cr", "Master stance": stance,
            HP: held, "Since the flip": since,
            "What changed today": changed, ("vs sector" if sub else "vs market"): rel, "Breadth": brd,
            "Driven by": drv, "21-session move": f"{r.mom * 100:+.1f}%" if np.isfinite(r.mom) else "—",
            "Signal strength": f"{r.z:+.2f}σ" if np.isfinite(r.z) else "—", "Stocks": stocks}


def _style(rows: pd.DataFrame, rel_col: str = "vs market"):
    return rows.style.map(
        lambda v: _REL_TINT.get(str(v).split(" · ")[0], ""), subset=[rel_col]).map(
        lambda v: "color:#facc15" if _HI in str(v) else "", subset=[c for c in rows if c == "What changed today"])


_OPEN_BG = "background-color: rgba(59,130,246,0.28); font-weight: 700"
_CAP = "sp_price_cap"             # 'Price up to ₹' box
_UNDER = "_sp_under"              # stocks at or under it on the board's day (search index rows)


def _cap() -> float | None:
    v = st.session_state.get(_CAP)
    return float(v) if v else None


def _cap_col() -> str:
    return f"≤ ₹{_cap():,.0f}"


_LIST = "sp_stock_list"           # 'Stocks shown' choice
_ALL = "All"


def _stock_list(day: date) -> tuple:
    """(choice, its names or None = show every stock, note) on `day`. Never breaks the page."""
    kind = st.session_state.get(_LIST) or _ALL
    if kind == _ALL:
        return _ALL, None, ""
    try:
        return (kind, *cached_stock_list(kind, day))
    except Exception as e:                                              # noqa: BLE001 - the full list stands
        return kind, None, f"the {kind} list could not be read ({type(e).__name__})"


# fixed widths on the clickable sector table: cut in two around the open sector, both pieces must line up
_W = {"Sector": 190, "Traded value ₹ Cr/day": 150, ip.ND: 150, "Master stance": 95, HP: 205,
      NEAR: 240, NEXT: 240, "Since the flip": 140, DLV: 175, "What changed today": 270, "vs market": 215,
      "Breadth": 135, "Driven by": 210, "21-session move": 110, "Signal strength": 105, "Stocks": 70,
      "Subsector": 330, "vs sector": 215,
      "Stock": 110, "Price now": 100, "Stance price": 125, "vs peers": 240, "Weight in subsector": 125,
      "Today": 70, "Delivery %": 85}


def _cap_col_in(rows: pd.DataFrame) -> bool:
    return bool(_cap()) and _cap_col() in rows


def _side_starts(stance) -> list:
    """Row numbers where a new Master stance group starts (LONG, then SHORT, then FLAT); [] when a stance is not in
    one piece, as a line would then separate nothing."""
    v = [str(x) for x in stance]
    at = [i for i in range(1, len(v)) if v[i] != v[i - 1]]
    return at if len(at) + 1 == len(set(v)) else []


def _side_lines(stance, n: int) -> str:
    """Thin light blue lines between the LONG, SHORT and FLAT rows."""
    return _lines_above(_side_starts(stance), n)


def _lines_above(at: list, n: int) -> str:
    """Thin light blue lines above the rows numbered in `at`, laid over the n-row table just above (a table cell has
    no border setting). Put both in one container with gap=None. Clicks pass through. Sorting by a header moves the rows in the browser only (the title then
    starts with an arrow), so the script hides the lines until the table is back in its own order."""
    if not at:
        return ""
    # the table is 38 + 35 n px high: a 35 px header, then 35 px a row
    lines = "".join(f'<div style="position:absolute;left:1px;right:1px;top:{35 * (k + 1) - (38 + 35 * n)}px;height:2px;'
                    'background:#7cc8ff;opacity:.85;pointer-events:none;z-index:1"></div>' for k in at)
    return f'''<div class="side-lines" style="position:relative;height:0">{lines}</div>
<script>
if (!window.__sideLines) window.__sideLines = setInterval(() => {{
  document.querySelectorAll(".side-lines").forEach(d => {{
    const box = d.closest('[data-testid="stVerticalBlock"]');
    const sorted = box && [...box.querySelectorAll('th[role="columnheader"]')].some(h => /^[\u2191\u2193]/.test(h.textContent));
    d.style.visibility = sorted ? "hidden" : "visible";
  }});
}}, 300);
</script>'''


def _config(rows: pd.DataFrame, helps: dict, fixed: bool) -> dict:
    return {c: ip._next_col(c, h, rows[c], _W[c]) if c in (ip.ND, NEAR, NEXT, DLV) else
            ip._tag_col(c, h, _W[c]) if c == "Master stance" else
            st.column_config.TextColumn(c, help=h, width=_W.get(c) if fixed else None)
            for c, h in helps.items() if c in rows}


def _table(t: pd.DataFrame, level: str = "sector", open_name: str | None = None, then: date | None = None,
           boxes: dict | None = None) -> None:
    """The table. `boxes` (sectors and subsectors, from `_tick_table`) puts two check boxes on every row; a row with
    one ticked (`open_name`) is marked ▾ and highlighted, the others ▸."""
    if level == "stock":
        rows = pd.DataFrame([_stock_cells(r) for r in t.itertuples()])
    else:
        rows = pd.DataFrame([_cells(r, level) for r in t.itertuples()])
    if "_under" in t and _cap():
        rows.insert(1, _cap_col(), t["_under"].to_numpy())
    if "_nd" in t:
        rows.insert(list(rows.columns).index("Master stance"), ip.ND, list(t["_nd"]))
    if "_dlv" in t:
        rows.insert(list(rows.columns).index("Since the flip"), DLV, list(t["_dlv"]))
    rows = rows[[c for c in rows if c != ip.TV] + [ip.TV]]
    if "_fnear" in t:
        at = rows.columns.get_loc(HP) + 1
        rows.insert(at, NEAR, list(t["_fnear"]))
        rows.insert(at + 1, NEXT, list(t["_fnext"]))
    col = {"sector": "Sector", "sub": "Subsector", "stock": "Stock"}[level]
    ids = t["name"] if level == "sub" else t["sector"]
    if boxes:
        rows[col] = [("▾ " if i == open_name else "▸ ") + v for i, v in zip(ids, rows[col])]
    opened = [v for i, v in zip(ids, rows[col]) if open_name is not None and i == open_name]
    helps = dict({"sub": _SUB_HELP, "stock": _STK_HELP}.get(level, _HELP))
    if _cap_col_in(rows):
        helps = {list(helps)[0]: helps[list(helps)[0]],
                 _cap_col(): "How many of this row's stocks closed at or under the 'Price up to' amount on this "
                             "session (stocks that printed in the last 21 sessions; only those 'Stocks shown' lets "
                             "through).",
                 **{k: v for k, v in list(helps.items())[1:]}}
    if "_next" in t:                         # back date: what each row did afterwards
        nx = pd.DataFrame(list(t["_next"]))
        rows = pd.concat([rows.reset_index(drop=True), nx.reset_index(drop=True)], axis=1)
        helps.update(_next_help(list(nx.columns)))
    if then is not None and "Price now" in rows:
        rows = rows.rename(columns={"Price now": f"Price on {then:%d %b}"})
        helps[f"Price on {then:%d %b}"] = "The stock's close on the back date, as printed that day."
        helps.pop("Price now", None)
    if "_next" in t:                         # back date: the outcome sits beside what was said, no scrolling
        first = [c for c in rows.columns[:1]] + [c for c in rows.columns if c.startswith("Price on") and
                                                 c not in nx.columns] + [c for c in (ip.ND,) if c in rows] + ["Master stance", HP] + [c for c in (NEAR, NEXT, DLV) if c in rows]
        first += [c for c in nx.columns if c not in first]
        rows = rows[first + [c for c in rows.columns if c not in first]]
    rows["Master stance"] = [[f"F{v}"] for v in rows["Master stance"]]       # the tag the futures columns use
    cfg = _config(rows, helps, bool(boxes) or level == "stock")
    if boxes:                                 # kept under names of their own: the subsector table counts its 'Stocks' too
        for i, (view, h) in enumerate(_SHOW[level].items()):
            rows.insert(i, _BOX + view, [x == open_name and view in boxes["seen"] for x in ids])
            cfg[_BOX + view] = st.column_config.CheckboxColumn(view, help=h, width=110 if view == "Subsectors" else 88)
        rows = rows.reset_index(drop=True)
    sty = _style(rows, {"sub": "vs sector", "stock": "vs peers"}.get(level, "vs market"))
    if opened:
        sty = sty.map(lambda v: _OPEN_BG if v in opened else "", subset=[col])
    if _H10 in rows:
        sty = sty.map(lambda v: _H10_TINT.get("mixed" if str(v).startswith("same on day") else str(v), ""),
                      subset=[_H10])
    box = st.container(gap=None)                 # no gap: the lines are placed from the table's bottom edge
    show = dict(hide_index=True, width="stretch", height=38 + 35 * len(rows), column_config=cfg)
    if boxes:                                 # the grid's own row tick is a single one: an editor whose other columns are locked
        box.data_editor(sty, num_rows="fixed", key=boxes["key"], on_change=_ticks, args=boxes["args"],
                        disabled=[c for c in rows if not c.startswith(_BOX)], **show)
    else:
        box.dataframe(sty, **show)
    lines = _side_lines(t["stance"], len(rows))
    if lines:
        box.html(lines, unsafe_allow_javascript=True)


_SEL = "sp_open_sector"       # (None, sector, its open boxes); without the third part = the first box
_FNO_READY = "_sp_fno_ready"  # the session whose options have been read in this browser session
_SUB = "sp_open_sub"          # (sector, subsector, its open boxes)
_BOX = "tick "
_WEEKS_TIP = ("Tick to open this row week by week, the last 12 weeks, right under it. Tick a week there to see its days. Both "
              "boxes can be ticked together.")
_SHOW = {"sector": {"Subsectors": "Tick to open the sector's subsectors right under it. Untick to close.", "Weeks": _WEEKS_TIP},
         "sub": {"Stocks": "Tick to open the subsector's stocks right under it. Untick to close.", "Weeks": _WEEKS_TIP}}


# _keys and _resolve: one-tick tables of the index's and the players' weekly pages (this page has two boxes a row)
def _keys(prefix: str, day: date, name: str | None) -> list:
    """(widget key, first row it shows) of the table pieces for this layout. A new layout gets new
    keys, so its pieces start with no ticked box: the open row is shown by ▾ and colour instead."""
    tag = f"{prefix}_{day:%Y%m%d}"
    if name is None:
        return [(f"{tag}_all", 0)]
    return [(f"{tag}_{name}_top", 0), (f"{tag}_{name}_bot", None)]


def _resolve(names: list, day: date, state: str, prefix: str, ctx: str | None = None) -> str | None:
    """The row to open, read BEFORE the table is drawn (a click's tick is already in the widget's
    state at the start of the rerun it caused), so the box can go right under that row.

    Click a row -> it opens under it. Click the open one again -> closes. A new date reopens the
    same name (the order changes with the date, so row numbers mean nothing). `ctx` = the sector a
    subsector belongs to: another sector's open subsector is not this one's."""
    prev = st.session_state.get(state)
    cur = prev[1] if prev and prev[0] == ctx and prev[1] in names else None
    k = names.index(cur) + 1 if cur else 0
    for key, off in _keys(prefix, day, cur):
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
        i = rows[0] + (k if off is None else off)
        if i < len(names):
            cur = None if names[i] == cur else names[i]
            break
    st.session_state[state] = (ctx, cur)
    return cur


def _opened(state: str, names: list, level: str, ctx: str | None = None) -> tuple:
    """(open row, which of its boxes are open); (None, ()) when nothing is. `ctx` = the sector a subsector belongs to:
    another sector's open subsector is not this one's. By name: the order changes with the date."""
    v = st.session_state.get(state)
    if not v or v[0] != ctx or v[1] not in names:
        return None, ()
    seen = tuple(x for x in _SHOW[level] if x in (v[2] if len(v) > 2 else (next(iter(_SHOW[level])),)))
    return (v[1], seen) if seen else (None, ())


def _set(state: str, v: tuple) -> None:
    st.session_state[state] = v
    st.session_state[f"{state}_n"] = st.session_state.get(f"{state}_n", 0) + 1     # fresh table keys: ticks come from state


def _show(state: str, names: list, level: str, ctx: str | None, name: str, view: str, on: bool) -> None:
    """Open or fold one box. Another row's tick moves there with that box alone: one row open at a time."""
    cur, seen = _opened(state, names, level, ctx)
    if not on and cur != name:
        return
    seen = seen if cur == name else ()
    left = tuple(x for x in _SHOW[level] if (on if x == view else x in seen))
    _set(state, (ctx, name, left) if left else (ctx, None))
    if on and state == _SEL:                 # a stock search closes: no two boxes ever show the same sector
        st.session_state[_FIND] = None


def _ticks(state: str, names: list, level: str, ctx: str | None, first: int, key: str) -> None:
    for i, ch in ((st.session_state.get(key) or {}).get("edited_rows") or {}).items():
        for c, on in ch.items():
            if c.startswith(_BOX) and first + int(i) < len(names):
                _show(state, names, level, ctx, names[first + int(i)], c[len(_BOX):], bool(on))


def _close(state: str, ctx: str | None) -> None:
    _set(state, (ctx, None))


def _tick_table(t: pd.DataFrame, names: list, state: str, prefix: str, day: date, level: str, under,
                ctx: str | None = None, then: date | None = None) -> None:
    """The table with two check boxes a row, cut under the open one: under(row, box) draws each open box there."""
    cur, seen = _opened(state, names, level, ctx)
    n = st.session_state.get(f"{state}_n", 0)
    k = names.index(cur) + 1 if cur else len(t)
    for a, b in ((0, k), (k, len(t))):
        if a >= b:
            continue
        key = f"{prefix}_{day:%Y%m%d}_{n}_{a}"
        _table(t.iloc[a:b], level, open_name=cur if a == 0 else None, then=then,
               boxes={"key": key, "seen": seen, "args": (state, names, level, ctx, a, key)})
        if a == 0 and cur:
            for view in seen:
                under(t.iloc[k - 1], view)


def _stocks(sector: str, sub: str, row, day: date, latest: date, mode: str = "sp", hl: str | None = None,
            end: date | None = None) -> None:
    if mode == "bt":
        sb, idle = cached_stock_stance_then(day, end, sector, sub, latest)
        if sb is not None and len(sb):
            sb = sb.assign(_next=[_next_cells(r, end, stock=True) for r in sb.itertuples()])
    else:
        sb, idle = cached_stock_stance_board(day, sector, sub, latest)
    with st.container(border=True):
        chip = sst.STANCE_CHIP.get(row["stance"], "—")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{sub} — stocks** · subsector {chip}"
                        + (f" {row['pressure']:.0%}" if np.isfinite(row["pressure"]) else ""),
                        width="stretch")
            st.button("Close", icon=":material/close:", key=f"{mode}_close_sub_{sector}_{sub}", on_click=_show,
                      args=(_BT_SUB if mode == "bt" else _SUB, [sub], "sub", sector, sub, "Stocks", False), width="content",
                      help="Fold the stocks away (or untick the subsector's box).")
        if sb is None or sb.empty:
            st.caption("No stock of this subsector printed on this session.")
            return
        cap, all_n = _cap(), len(sb)
        kind, only, why = _stock_list(day)
        if why:
            st.caption(f":orange[⚠ {why}" + ("; every stock is shown]" if only is None else "]"))
        if only is not None:
            on = sb["sector"].astype(str).isin(only)
            idle = [x for x in idle if x in only]
            if hl and not on[sb["sector"].astype(str) == hl].all():
                st.caption(f":orange[{hl} is not in {kind}: listed because you searched for it]")
            sb = sb[on | (sb["sector"].astype(str) == (hl or ""))]
            if sb.empty:
                st.caption(f"None of its {all_n} stocks is in {kind} on {day:%d %b %Y}. Choose 'All' above to see them.")
                return
        listed = len(sb)
        if cap:
            px = pd.to_numeric(sb["px_now"], errors="coerce")
            sb = sb[(px <= cap) | (sb["sector"].astype(str) == (hl or ""))]
            if sb.empty:
                st.caption(f"None of its {listed} {kind + ' ' if only is not None else ''}stocks closed at or under "
                           f"₹{cap:,.0f} on this session.")
                return
        n = sb["stance"].value_counts()
        liq = sb[sb["liquid"] & (sb["rstance"] != "no data")]
        bits = [f":green[**{n.get('long', 0)} LONG**] · :red[**{n.get('short', 0)} SHORT**] · "
                f"**{n.get('flat', 0)} FLAT**"]
        if len(liq) >= 2:
            a, b = liq.loc[liq["rmom"].idxmax()], liq.loc[liq["rmom"].idxmin()]
            bits.append(f"furthest ahead of its peers: **{a['sector']}** ({a['rmom'] * 100:+.1f} pts) · "
                        f"furthest behind: **{b['sector']}** ({b['rmom'] * 100:+.1f} pts)")
        ill = int((~sb["liquid"]).sum())
        if ill:
            bits.append(f"{ill} illiquid (under ₹1 Cr/day) listed after the others")
        if idle:
            bits.append("no trade this session: " + ", ".join(idle))
        if len(sb) < all_n:
            bits.insert(0, f"showing **{len(sb)} of {all_n}**: " + ", ".join(
                ([kind] if only is not None else []) + ([f"at or under ₹{cap:,.0f}"] if cap else [])))
        st.caption(" · ".join(bits))
        sb = _with_fno(_with_next(sb, "stock", day, sector, sub), "stock", day)
        _table(sb, "stock", open_name=hl, then=day if mode == "bt" else None)
        st.caption(
            f"**A record of each stock, not a call.** Pressure carries down to single stocks (AUC {_K['auc']:.2f}, "
            "unseen years): it says how long a label lasts. **Direction does not — it reverses:** inside a "
            f"subsector, stocks ahead of their peers then lagged them by {abs(_K['lead_5'][0]):.2f}% over the next 5 "
            f"sessions (t {_K['lead_5'][1]:+.1f}, negative {_K['years_neg']} years), and LONG-stance stocks lagged "
            f"SHORT ones (t {_K['own_5'][1]:+.1f}). Small, under trading costs, and somewhat flattered: today's map "
            "leaves out companies that later delisted (laggards that died kept lagging) — the recent years, with "
            "94% of turnover mapped, still show it. A LONG here is not a buy.")


def _subsectors(sector: str, row, day: date, latest: date, mode: str = "sp", hl: str | None = None,
                end: date | None = None) -> None:
    """The sector's subsector box. mode 'sp' = under the main table's row; 'sq' = inside the stock
    search result (own widget keys, its Close clears the search, `hl` = the stock to highlight)."""
    sb = cached_sub_stance_board(day, sector, latest)
    with st.container(border=True):
        chip = sst.STANCE_CHIP.get(row["stance"], "—")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{sector} — subsectors** · sector {chip}"
                        + (f" {row['pressure']:.0%}" if np.isfinite(row["pressure"]) else ""),
                        width="stretch")
            if mode == "bt":
                st.button("Close", icon=":material/close:", key=f"bt_close_{sector}", on_click=_show,
                          args=(_BT_SEL, [sector], "sector", None, sector, "Subsectors", False), width="content", help="Fold the subsectors away.")
            elif mode == "sq":
                st.button("Close", icon=":material/close:", key=f"sq_close_{sector}", on_click=_clear_find,
                          width="content", help="Clear the stock search.")
            else:
                st.button("Close", icon=":material/close:", key=f"sp_close_{sector}", on_click=_show,
                          args=(_SEL, [sector], "sector", None, sector, "Subsectors", False), width="content",
                          help="Fold the subsectors away (or untick the sector's box).")
        if sb is None or sb.empty:
            st.caption("No subsector reading for this sector on this session.")
            return
        n = sb["stance"].value_counts()
        lead = sb[(sb["rstance"] == "long") & ~sb["thin"]].sort_values("rmom", ascending=False)
        lag = sb[(sb["rstance"] == "short") & ~sb["thin"]].sort_values("rmom")
        bits = [f":green[**{n.get('long', 0)} LONG**] · :red[**{n.get('short', 0)} SHORT**] · "
                f"**{n.get('flat', 0)} FLAT**"]
        if len(lead):
            bits.append(f"leading the sector: **{lead['name'].iloc[0]}** ({lead['rmom'].iloc[0] * 100:+.1f} pts)")
        if len(lag):
            bits.append(f"dragging it: **{lag['name'].iloc[0]}** ({lag['rmom'].iloc[0] * 100:+.1f} pts)")
        st.caption(" · ".join(bits) + (" (leader and dragger picked among baskets of 3+ stocks)"
                                         if len(lead) or len(lag) else "") + " · :blue[**tick Stocks to open a row's stocks, Weeks for its last 12 weeks**]")
        ok = st.session_state.get(_UNDER)
        if mode != "bt" and ok is not None:
            cnt = ok[ok["sector"] == sector]["sub"].value_counts()
            sb = sb.assign(_under=sb["name"].astype(str).map(cnt).fillna(0).astype(int).to_numpy())
        if mode == "bt":
            rp = cached_sub_stance_replay(day, end, sector, latest)
            m = {r.sector: r for r in rp.itertuples()} if rp is not None and len(rp) else {}
            sb = sb.assign(_next=[_next_cells(m[k_], end) if k_ in m else {} for k_ in sb["sector"]])
        sb = _with_fno(_with_next(sb, "sub", day), "sub", day, sector)
        names = list(sb["name"].astype(str))
        state = _BT_SUB if mode == "bt" else _SUB
        _tick_table(sb, names, state, f"{mode}_sub_{sector}", day, "sub",
                    lambda r, view: _stocks(sector, str(r["name"]), r, day, latest, mode, hl, end) if view == "Stocks" else
                    sector_weekly_table.render(sector, str(r["name"]), day, latest,
                                               (_show, (state, names, "sub", sector, str(r["name"]), "Weeks", False)), mode),
                    ctx=sector)
        single = int((sb["n_med"] < 1.5).sum())
        st.caption(
            f"**A record of the sector's business lines, not a forecast.** {len(sb)} subsectors"
            + (f", {single} of them a single stock (that row is the stock, named in it)" if single else "")
            + ". Inside each side, baskets of 3+ stocks are listed first, 1-2 stock rows after them"
            + ". Which subsector leads its sector has NOT kept leading over the next two weeks (tested 2018-26, "
              f"t {_SS['lead_lag_10'][1]:+.1f}). Pressure is re-measured on subsectors and holds (AUC "
              f"{_SS['auc_3plus']:.2f}): it says how long a label lasts.")


def _under_sector(state: str, names: list, day: date, latest: date, mode: str = "sp", end: date | None = None):
    """What a sector's two boxes open."""
    def under(r, view) -> None:
        sector = str(r["sector"])
        if view == "Subsectors":
            _subsectors(sector, r, day, latest, mode=mode, end=end)
        else:
            sector_weekly_table.render(sector, "", day, latest, (_show, (state, names, "sector", None, sector, "Weeks", False)), mode)
    return under


_FIND = "sp_find_stock"


def _on_find() -> None:
    """A stock was picked: open its sector and subsector in the search box (the main table's open
    sector folds, so no two boxes show the same sector)."""
    sym = st.session_state.get(_FIND)
    idx = st.session_state.get("_sp_find_idx")
    _close(_SEL, None)
    if sym and idx is not None and sym in idx.index:
        _set(_SUB, (idx.at[sym, "sector"], idx.at[sym, "sub"]))


def _clear_find() -> None:
    st.session_state[_FIND] = None


def _found(sym: str, idx: pd.DataFrame, t: pd.DataFrame, d0: pd.Timestamp, latest: date) -> None:
    """Search result, cascade: the stock's sector row -> its subsectors (its own open) -> its stocks
    (it highlighted), right under the search bar."""
    r = idx.loc[sym]
    sector, sub = str(r["sector"]), str(r["sub"])
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{sym}**" + (f" · {r['company']}" if r["company"] else "")
                        + f" · {sector} › {sub}", width="stretch")
            st.button("Clear", icon=":material/close:", key="sq_clear", on_click=_clear_find, width="content",
                      help="Clear the stock search.")
        if pd.Timestamp(r["last"]) < d0:
            st.caption(f":orange[{sym} did not trade on {d0:%d %b %Y}: last print {pd.Timestamp(r['last']):%d %b %Y}. "
                       "Its sector and subsector are shown; the stock is listed as 'no trade this session'.]")
        sb, _ = cached_stock_stance_board(d0.date(), sector, sub, latest)
        me = sb[sb["sector"].astype(str) == sym] if sb is not None and len(sb) else pd.DataFrame()
        if len(me):
            c = _stock_cells(me.iloc[0])
            held, _, press = c[HP].partition(" | ")
            k = int(np.flatnonzero(sb["sector"].astype(str).to_numpy() == sym)[0]) + 1
            st.markdown(f"**{c['Master stance']}** · {held} · stance price {c['Stance price']} → "
                        f"now {c['Price now']} ({c['Since the flip']}) · pressure {press or '—'} · "
                        f"vs peers {c['vs peers']} · row {k} of {len(sb)} in its subsector, highlighted below")
        row = t[t["sector"].astype(str) == sector]
        if row.empty:
            st.caption(f"No reading for {sector} on this session.")
            return
        _table(_with_fno(row, "sector", d0.date()), "sector", open_name=sector)
        _subsectors(sector, row.iloc[0], d0.date(), latest, mode="sq", hl=sym)


def render_board(selected_date: date) -> None:
    latest = cached_sector_stance_latest()
    if latest is None:
        st.warning("No cash-market data yet. Run a backfill first.")
        return
    day = min(selected_date, latest)
    t = cached_sector_stance_board(day, latest)
    if t is None or t.empty:
        st.caption("No sector reading for this session yet: the newest cash file is still being read in — "
                   "try again in a few minutes.")
        return
    d0 = pd.Timestamp(t["trade_date"].iloc[0])
    t = _with_next(t, "sector", d0.date())
    n = t["stance"].value_counts()
    p = cached_sector_stance_panel(latest)[0]
    mk = p[p["trade_date"] <= d0].groupby("sector", observed=True).tail(sst.MOM_N)
    mkt = mk.drop_duplicates("trade_date")["mkt"].sum()
    st.markdown(f"#### Sector by sector — master stance after the close of {d0:%a %d %b %Y}")
    big_moves_box.render(d0.date(), latest, dict(zip(t["sector"].astype(str), t["stance"].astype(str))))
    st.caption(f":green[**{n.get('long', 0)} LONG**] · :red[**{n.get('short', 0)} SHORT**] · "
               f"**{n.get('flat', 0)} FLAT** · Nifty 500 over the same 21 sessions: {mkt * 100:+.1f}% · "
               f"Master stance is built from each sector's stocks in the NSE cash file (cash prices; futures and options have their own two columns), one update a "
               f"session; its own ₹1 Cr/day floor — the sidebar's Min Traded Value filter applies to the older "
               f"table further down, not here · "
               f":blue[**tick Subsectors to open a sector, Weeks for its last 12 weeks**]")
    if d0.date() != selected_date:
        st.caption(f":orange[No session on {selected_date:%d %b %Y}: showing {d0:%d %b %Y}, the one before.]")
    names = list(t["sector"].astype(str))
    pick = _opened(_SEL, names, "sector")[0]
    # ── controls on top: back date (left), stock search (right) ──
    idx = cached_stock_search(d0.date(), latest)
    st.session_state["_sp_find_idx"] = idx
    if st.session_state.get(_FIND) is not None and (idx.empty or st.session_state[_FIND] not in idx.index):
        st.session_state[_FIND] = None                    # a stock with no print near this date
    # the line beside the back-date box exists only while a date is in use; otherwise the row closes up
    if _bt_in_range(st.session_state.get(_BT_KEY), day):
        c1, c2, c3, c4, c5 = st.columns([0.85, 1.0, 1.15, 0.6, 1.0], vertical_alignment="bottom")
    else:
        c1, c3, c4, c5 = st.columns([0.85, 2.15, 0.6, 1.0], vertical_alignment="bottom")
        c2 = None
    with c5:
        st.segmented_control(
            "Stocks shown", [_ALL, sl.FNO, sl.N500], default=_ALL, key=_LIST, width="stretch",
            help="Which stocks an opened subsector lists. Every sector, subsector and stock keeps the same stance, "
                 "pressure and weights: they are always read on all the stocks.\n\n"
                 "**All** = no filter. **F&O** = stocks with stock futures on the board's session (a back date uses "
                 "that day's own list). **Nifty 500** = NSE's list, saved daily from 24 Dec 2026; earlier dates use "
                 "that first list.\n\nWorks together with 'Price up to'. A stock you search for is always shown.")
    with c4:
        st.number_input("Price up to ₹", min_value=0.0, value=None, step=50.0, format="%.0f", key=_CAP,
                        placeholder="any",
                        help="Only stocks that closed at or under this price on the board's session: each sector "
                             "and subsector gets a count column, an opened subsector lists only those stocks "
                             "(the back date uses that day's close). Empty = every stock.")
    cap = _cap()
    if cap and not idx.empty:
        px = cached_stock_close(d0.date()).reindex(idx.index)
        ok = idx[px <= cap]
        kind, only, _ = _stock_list(d0.date())
        if only is not None:
            ok = ok[ok.index.isin(only)]
        st.session_state[_UNDER] = ok
        t = t.assign(_under=t["sector"].astype(str).map(ok["sector"].value_counts()).fillna(0).astype(int).to_numpy())
    else:
        ok = None
        st.session_state[_UNDER] = None
    with c3:
        sym = st.selectbox(
            "Find a stock", options=list(idx.index) if not idx.empty else [], index=None, key=_FIND,
            on_change=_on_find, placeholder="Type a symbol, company, sector or subsector …",
            format_func=lambda x: f"{x} · {idx.at[x, 'company']} · {idx.at[x, 'sector']} › {idx.at[x, 'sub']}"
            if x in idx.index else str(x),
            help="Opens the stock's sector, then its subsector, then its stocks with it highlighted — right "
                 "here, no scrolling. Every stock mapped to a sector that traded in the last 21 sessions.")
    if ok is not None:
        st.caption(f"**{len(ok)} {kind + ' ' if only is not None else ''}stocks** closed at or under ₹{cap:,.0f} on {d0:%d %b %Y} · the "
                   f"'{_cap_col()}' column counts them per sector · open a sector, then a subsector, to see them")
    found = st.container()
    bt = st.container()
    main = st.empty()
    if st.session_state.get(_FNO_READY) != d0.date() and pick is None:
        with main.container():              # first view of a session: the options read takes ~30 s, futures at once
            _table(_with_fno(t, "sector", d0.date(), wait=False), "sector")
        with st.spinner("Reading the stocks' options (about half a minute, once per session)…"):
            _with_fno(t, "sector", d0.date())
    st.session_state[_FNO_READY] = d0.date()
    with bt:
        _backtest(day, latest, c1, c2)
    if sym:
        with found:
            _found(sym, idx, t, d0, latest)
    # the table is cut under the open sector: its subsectors sit right below its own row, the rest of
    # the sectors carry on under the box (with their header again); same one level down for stocks
    t = _with_fno(t, "sector", d0.date())
    with main.container():
        _tick_table(t, names, _SEL, "sp_tbl", d0.date(), "sector", _under_sector(_SEL, names, d0.date(), latest))
    notes = _alone_note(t) + _fno_note(d0.date(), t)
    thin = t[t["thin"]]
    if len(thin):
        notes.append("thin basket (fewer than 5 traded stocks most days): " + ", ".join(thin["sector"]))
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))
    st.caption(
        "**Description of each sector, not a call.** The stance is the commodity board's trend rule; on NSE "
        "sectors 2018-26 following it earned nothing. **Pressure** is measured: how LONG the label tends to last "
        f"(AUC {sst.PRESS_STUDY['auc']:.2f}), not how far the sector goes. **★ 52-week high**: such "
        "sectors did a little better than the others over the next two weeks, but on NSE's own sector indices the same "
        "test is within luck. **Sectors move together**: 20 SHORT sectors are about 2–3 separate readings, not 20, and "
        "many SHORTs have not meant a falling market next. Membership is today's "
        "map applied to the past (a company that delisted before it was mapped is missing from its sector's "
        "history). Hover a column title for its definition and the numbers behind it.")


# ── back date: the table on a past session, and what happened after it ───────────────────────
_BT_KEY = "sp_bt_day"
_BT_SEL = "sp_bt_open_sector"     # back-date box: its own open sector / subsector, never the live table's
_BT_SUB = "sp_bt_open_sub"
_H10 = "Same 10 sessions later?"
_H10_TINT = {"yes": "background-color: rgba(38,166,91,0.30)", "no": "background-color: rgba(229,57,53,0.30)",
             "mixed": "background-color: rgba(255,193,7,0.25)"}


def _next_cells(r, end: date, stock: bool = False) -> dict:
    """Back date: what a subsector / stock row did after the back date, up to `end`."""
    h10 = ("—" if r.stance == "no data" else "not 10 sessions yet") if r.held10 is None or pd.isna(r.held10) else \
        "same on day 10, changed in between" if (r.held10 and np.isfinite(r.flip_n) and r.flip_n <= sst.PRESS_H) else \
        ("yes" if r.held10 else "no")
    if np.isfinite(r.flip_n):
        ch = (f"{pd.Timestamp(r.flip_date):%d %b} → {sst.STANCE_CHIP.get(r.flip_to, r.flip_to)} "
              f"after {int(r.flip_n)} session{'s' if r.flip_n != 1 else ''}")
    else:
        ch = "—" if r.stance == "no data" else f"never (still {sst.STANCE_CHIP.get(r.stance, '—')})"
    mv = _pct(r.hold_sig) if r.stance in ("long", "short") else (f"{_pct(r.hold_ret)} · no side"
                                                                 if r.stance == "flat" else "—")
    out = {_H10: h10, "Label changed": ch, "Move until it changed": mv,
           f"Label on {end:%d %b}": sst.STANCE_CHIP.get(r.st_end, "—") if isinstance(r.st_end, str) else "—"}
    if stock:
        pe, p0, pr = r.px_end, r.px_d0, r.px_now
        out[f"Price on {end:%d %b}"] = f"₹{pe:,.2f}" if np.isfinite(pe) else "—"
        if np.isfinite(r.move_end):
            d = {"long": 1, "short": -1}.get(r.stance, 0)
            mvs = f"{r.move_end * 100:+.1f}%"
            if d:
                mvs += " · went its way" if d * r.move_end > 5e-4 else " · went against" if d * r.move_end < -5e-4 else ""
            if np.isfinite(pr) and pr > 0 and abs(p0 / pr - 1) > 0.005:
                mvs += " (adj.)"
            out["Move since then"] = mvs
        else:
            out["Move since then"] = "—"
    return out


def _next_help(cols: list) -> dict:
    h = {_H10: "What Pressure forecast on the back date: is the label the same 10 sessions on? Green = yes, red = "
               "no, yellow = same on day 10 but changed and came back in between.",
         "Label changed": "The first session after the back date the label changed, to what, after how many sessions.",
         "Move until it changed": "From the back date's close to the close of the session the label changed (or "
                                  "the latest date), signed by the side: positive = went the stance's way.",
         "Move since then": "Close on the latest date over the close on the back date, minus 1 -- unsigned. 'went "
                            "its way' = the direction the stance said. '(adj.)' = a split / bonus / demerger in "
                            "between, the back-date price put on today's share basis."}
    out = {}
    for c in cols:
        if c in h:
            out[c] = h[c]
        elif c.startswith("Label on"):
            out[c] = "The label on the latest date of the window."
        elif c.startswith("Price on"):
            out[c] = "The stock's close on the latest date of the window."
    return out
_BT_FIRST = date(2018, 8, 1)


def _bt_in_range(v, day: date) -> bool:
    return v is not None and _BT_FIRST <= v < day


def _backtest(day: date, latest: date, c1, c2) -> None:
    """`c2` = the slot for the line beside the box; None when no date is in use."""
    hi = day - timedelta(days=1)
    v = st.session_state.get(_BT_KEY)
    if v is not None and not _bt_in_range(v, day):
        st.session_state[_BT_KEY] = None
    pick = c1.date_input(
        "Back date testing", value=None, min_value=_BT_FIRST, max_value=hi, key=_BT_KEY, format="DD/MM/YYYY",
        help="Pick a past date: the table exactly as it read after that day's close (only data known then, "
             "pressure fitted only on outcomes known then), and what each sector did afterwards up to the "
             "trading date in the sidebar. Clear the box to hide it. Stances exist from 30 Jul 2018; Pressure "
             "from about Mar 2019 (it needs 2,000 known outcomes to fit on) — earlier dates show it as '—'.")
    if pick is None:
        return
    said = cached_sector_stance_board(pick, latest)
    if said is None or said.empty:
        c2.caption(f"No sector reading on or before {pick:%d %b %Y}.")
        return
    d0 = pd.Timestamp(said["trade_date"].iloc[0])
    c2.caption(f"Below: what this table said on {d0:%d %b %Y}, and what happened next up to {day:%d %b %Y}.")
    rep = cached_sector_stance_replay(d0.date(), day, latest)
    with st.container(border=True):
        st.markdown(f"#### Back date · {d0:%a %d %b %Y} → {day:%a %d %b %Y}")
        if d0.date() != pick:
            st.caption(f"You picked {pick:%a %d %b}: no session that day, so the one before.")
        st.markdown("**1 · What the table said then** · :blue[**tick Subsectors to open a sector as it read on "
                    f"{d0:%d %b}, with what each row did up to {day:%d %b}; Weeks for the 12 weeks up to {d0:%d %b}**]")
        with st.spinner("Reading the stocks' options for that date (about half a minute the first time)…"):
            said = _with_fno(_with_next(said, "sector", d0.date()), "sector", d0.date())
        names = list(said["sector"].astype(str))
        _tick_table(said, names, _BT_SEL, "bt_tbl", d0.date(), "sector",
                    _under_sector(_BT_SEL, names, d0.date(), latest, "bt", day))
        fno = _fno_note(d0.date(), said)
        if fno:
            st.markdown(" · ".join(f":orange[⚠ {x}]" for x in fno))
        if rep is None or rep.empty or int(rep["after"].max()) == 0:
            st.caption("No sessions on record after that date yet.")
            return
        k = int(rep["after"].max())
        st.markdown(f"**2 · What happened next** — {k} session{'s' if k != 1 else ''} after the close of {d0:%d %b}")
        rows = pd.DataFrame([_bt_cells(r) for r in rep.itertuples()])
        held = ["mixed" if (h is not None and bool(h) and np.isfinite(f) and f <= sst.PRESS_H) else
                (None if h is None else bool(h)) for h, f in zip(rep["held10"], rep["flip_n"])]
        tint = {True: "background-color: rgba(38,166,91,0.30)", False: "background-color: rgba(229,57,53,0.30)",
                "mixed": "background-color: rgba(255,193,7,0.25)"}
        sty = rows.style.apply(lambda col: [tint.get(h, "") for h in held],
                               subset=["Still the same 10 sessions later?"])
        sty = sty.map(lambda v: _TINT.get(str(v).split(" · ")[0], ""), subset=["Said then"])
        st.dataframe(sty, hide_index=True, width="stretch", height=38 + 35 * len(rows), column_config={
            c: st.column_config.TextColumn(c, help=h) for c, h in _BT_HELP.items()})
        st.markdown(_bt_story(rep))
        st.caption("**How to read it.** The label is only known at the close, so the move is close-to-close: from "
                   "the back date's close to the close of the session the label changed (or the latest date). "
                   "Sector returns are gross, before costs (about 0.2% a round trip on a basket). **One date is one "
                   "example, not proof:** a 70% pressure means about 3 in 10 such labels DO change, and sectors "
                   "move together — one market turn flips many rows at once, so a single date's 20 rows are "
                   "closer to one or two independent examples than to 20.")


_BT_HELP = {
    "Sector": "The sector, in the order the table showed it that day.",
    "Said then": "Master stance and pressure on the back date, computed only from data up to that day.",
    "Still the same 10 sessions later?": "What Pressure forecast: is the label the same 10 sessions on? Green = "
                                         "yes, red = no, yellow = same on day 10 but it changed and came back "
                                         "in between. Blank = fewer than 10 sessions yet.",
    "Label changed": "The first session the label changed, to what, and after how many sessions.",
    "Move until it changed": "The sector's move from the back date's close to the close of the session the label "
                             "changed (or the latest date), signed by the side: positive = went the stance's way.",
    "Best / worst on the way": "The best and worst signed point along that hold.",
    "vs Nifty 500, 10 sessions": "The sector's 10-session move minus the Nifty 500's, in percentage points.",
    "Label now": "The label on the latest date of the window.",
}


def _pct(v) -> str:
    return f"{v * 100:+.1f}%" if v is not None and np.isfinite(v) else "—"


def _bt_cells(r) -> dict:
    said = sst.STANCE_CHIP.get(r.stance, "—")
    if r.stance in ("long", "short") and np.isfinite(r.pressure):
        said += f" · {r.pressure:.0%}"
    if r.held10 is None:
        h10 = "—" if r.stance == "no data" else "not 10 sessions yet"
    elif r.held10 and np.isfinite(r.flip_n) and r.flip_n <= sst.PRESS_H:
        h10 = "same on day 10, changed in between"
    else:
        h10 = "yes" if r.held10 else "no"
    if np.isfinite(r.flip_n):
        ch = (f"{pd.Timestamp(r.flip_date):%d %b} → {sst.STANCE_CHIP.get(r.flip_to, r.flip_to)} "
              f"after {int(r.flip_n)} session{'s' if r.flip_n != 1 else ''}")
    else:
        ch = f"never (still {sst.STANCE_CHIP.get(r.stance, '—')})"
    mv = _pct(r.hold_sig) if r.stance in ("long", "short") else f"{_pct(r.hold_ret)} · no side"
    return {"Sector": r.sector, "Said then": said, "Still the same 10 sessions later?": h10, "Label changed": ch,
            "Move until it changed": mv, "Best / worst on the way": f"{_pct(r.best)} / {_pct(r.worst)}",
            "vs Nifty 500, 10 sessions": f"{r.rel10 * 100:+.1f} pts" if np.isfinite(r.rel10) else "—",
            "Label now": sst.STANCE_CHIP.get(r.st_end, "—") if r.st_end else "—"}


def _bt_story(rep: pd.DataFrame) -> str:
    d = rep[rep["stance"].isin(["long", "short"]) & rep["held10"].notna()]
    if d.empty:
        return "Too few sessions since then to score the pressure forecast."
    out = [f"**{int(d['held10'].sum())} of {len(d)}** LONG / SHORT labels were the same 10 sessions later "
           f"(pressure expected {d['pressure'].mean():.0%})."]
    hi = d[d["pressure"] >= 0.65]
    lo = d[d["pressure"] < 0.5]
    if len(hi):
        out.append(f"Pressure 65%+: {int(hi['held10'].sum())} of {len(hi)} held.")
    if len(lo):
        out.append(f"Under 50%: {int(lo['held10'].sum())} of {len(lo)} held.")
    w = d[np.isfinite(d["hold_sig"])]
    if len(w):
        out.append(f"Moved the stance's way until the label changed: {int((w['hold_sig'] > 0).sum())} of {len(w)}.")
    return " ".join(out)
