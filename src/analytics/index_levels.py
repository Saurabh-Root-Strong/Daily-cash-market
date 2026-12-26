"""Support | resistance per row of Index Performance's month-by-month table.

Two sources, both put on one scale (index points):

* FUTURES: the session that added the most open interest, at that session's average price
  ((high + low + close) / 3). Price now above it = those positions are longs in profit (long build-up),
  the level is a support. Now below = shorts in profit (short build-up), a resistance. Within FLAT of it
  = no side taken yet, no level.
* OPTIONS: call open interest at each strike above the index (resistance), put open interest at each
  strike below it (support).

Each side shows ONE level, the nearer of the two: the strike holding the most open interest, or the futures
level when price would meet that one first. They are not added up: options open interest is many times the futures', so a sum
would hide the futures level nearly always. A strike already passed is not a level: a call strike under the
index resists nothing. Description of where positions sit, not a forecast:
scripts/study_index_levels.py.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

# scripts/study_index_levels.py, 4 indices, every third session Jan 2022 - Dec 2026. Shares of days: the index
# touched / closed past the options strike within 2 sessions, against any price as far away
STUDY = {"days": 408, "res": (0.33, 0.35, 0.22, 0.23), "sup": (0.38, 0.37, 0.22, 0.23), "t_max": 1.9}

FLAT = 0.001            # 0.1% = about 25 Nifty points: closer than this is "at" the level, not away from it
MERGE = 0.002           # a futures level this near the strike is the same level: the strike is shown
MIN_LOTS = 100          # contracts a level must hold to be called one
SHORT_N = 5             # the next 1-2 days row reads the last 5 sessions, like its other columns
BOOK_N = 63             # ALL MONTHS: sessions searched for the biggest addition (three listed months)
REACH = 2.0             # next 1-2 days: only levels within this many usual 2-session moves
VOL_N = 21


def usual_move(close: pd.Series, h: int = 2) -> float:
    """Usual size of an h-session move (1 standard deviation), from the last VOL_N daily moves."""
    r = np.log(close.astype("float64")).diff().dropna().tail(VOL_N)
    return float(r.std() * np.sqrt(h)) if len(r) >= 10 else np.nan


def _side(px: float, now: float) -> str:
    rel = now / px - 1
    return "flat" if abs(rel) <= FLAT else "long" if rel > 0 else "short"


def futures_build(f: pd.DataFrame, spot: float) -> dict | None:
    """The biggest open-interest addition of ONE contract. `f`: trade_date, high, low, close, oi, chg,
    up to the day read. The level is moved to index points by today's gap between future and index."""
    f = f.sort_values("trade_date")
    if f.empty or not f["chg"].max() > 0:
        return None
    now, r = f.iloc[-1], f.loc[f["chg"].idxmax()]
    ok = r["high"] > 0 and r["low"] > 0
    px = float((r["high"] + r["low"] + r["close"]) / 3) if ok else float(r["close"])
    if not (px > 0 and now["close"] > 0 and now["oi"] > 0):
        return None
    return dict(day=pd.Timestamp(r["trade_date"]), price=px, add=float(r["chg"]),
                size=float(min(r["chg"], now["oi"])), side=_side(px, float(now["close"])),
                level=spot * px / float(now["close"]))


def book_build(f: pd.DataFrame, ix: pd.DataFrame, n: int) -> dict | None:
    """The same for every contract together over the last `n` sessions, so a roll from one month to the
    next cancels out. Priced on the index itself (`ix`: high, low, close by day)."""
    chg = f.groupby("trade_date")["chg"].sum().sort_index().tail(n)
    chg = chg[chg.index.isin(ix.index)]
    if chg.empty or not chg.max() > 0:
        return None
    d = chg.idxmax()
    r, spot = ix.loc[d], float(ix["close"].iloc[-1])
    ok = r["high"] > 0 and r["low"] > 0
    px = float((r["high"] + r["low"] + r["close"]) / 3) if ok else float(r["close"])
    oi = float(f.loc[f["trade_date"] == f["trade_date"].max(), "oi"].sum())
    if not oi > 0:
        return None
    return dict(day=pd.Timestamp(d), price=px, add=float(chg.max()), size=float(min(chg.max(), oi)),
                side=_side(px, spot), level=px)


def pick(o: pd.DataFrame, fut: dict | None, spot: float, lot: float | None = None,
         reach: float | None = None) -> dict:
    """{'sup': {...}, 'res': {...}}, each {'opt': strike, 'opt_oi': shares, 'fut': futures level}, None where
    there is none. `o`: K, side (CE / PE), oi. `reach` = furthest share of the index worth showing."""
    floor = MIN_LOTS * float(lot or 1)
    far = reach if reach is not None and np.isfinite(reach) else np.inf
    out = {}
    for name, cp, fside in (("sup", "PE", "long"), ("res", "CE", "short")):
        s = o[(o["side"] == cp) & (o["oi"] > 0)].groupby("K")["oi"].sum()
        away = (s.index / spot - 1) * (1 if name == "res" else -1)
        s = s[(away > FLAT) & (away <= far) & (s.to_numpy() >= floor)]
        # the most open interest; a tie goes to the nearer strike
        k = min(s.index[s == s.max()], key=lambda x: abs(x - spot)) if len(s) else None
        lv = None
        if fut and fut["side"] == fside and fut["size"] >= floor and abs(fut["level"] / spot - 1) <= far:
            lv = float(fut["level"])
            if k is not None and (abs(lv / k - 1) <= MERGE or abs(lv - spot) > abs(k - spot)):
                lv = None                      # the same place, or behind the strike
        out[name] = dict(opt=None if k is None else float(k), opt_oi=0.0 if k is None else float(s[k]), fut=lv)
    return out


def text(r: dict | None) -> str:
    """'25,000 | 25,677': support | resistance, the nearer level of each side (`pick` keeps a futures level
    only when it is nearer than the strike)."""
    if not r:
        return "—"
    def one(x):
        k = x["fut"] or x["opt"]
        return f"{k:,.0f}" if k else "—"
    a, b = one(r["sup"]), one(r["res"])
    return "—" if a == b == "—" else f"{a} | {b}"


def rows(day, fut: pd.DataFrame, opt: pd.DataFrame, ix: pd.DataFrame, lot: float | None = None,
         lots: dict | None = None) -> dict:
    """Levels per table row: keys 'short' (next 1-2 days), each futures expiry (Timestamp) and 'all'.

    `fut`: trade_date, expiry, high, low, close, oi, chg up to `day`; `opt`: expiry, K, side, oi on `day`;
    `ix`: the index's high, low, close by session, ending on `day`. A contract settling on `day` has no
    level left. Open interest in shares."""
    d0 = pd.Timestamp(day)
    if ix.empty or ix.index[-1] != d0:
        return {}
    spot = float(ix["close"].iloc[-1])
    opt = opt[opt["expiry"] > d0]
    live = sorted({pd.Timestamp(e) for e in fut.loc[fut["trade_date"] == d0, "expiry"]} - {d0})
    out = {}
    for e in live:
        b = futures_build(fut[fut["expiry"] == e], spot)
        out[e] = dict(fut=b, spot=spot,
                                    **pick(opt[opt["expiry"] == e], b, spot, (lots or {}).get(e) or lot))
    if live:
        mv = usual_move(ix["close"])
        for key, n, reach in (("short", SHORT_N, REACH * mv if np.isfinite(mv) else None), ("all", BOOK_N, None)):
            b = book_build(fut, ix, n)
            out[key] = dict(fut=b, spot=spot, reach=reach, **pick(opt, b, spot, lot, reach))
    return out


def get_levels(day: date, symbol: str, lot: float | None = None, lots: dict | None = None) -> dict:
    """`rows` for one index from the F&O and index files, using nothing after `day`."""
    from src.analytics import options_board as ob
    from src.data.repository import query_dataframe
    day = ob._as_date(day)
    start = (pd.Timestamp(day) - pd.Timedelta(days=130)).date()
    fut = query_dataframe(
        """SELECT trade_date, expiry_date AS expiry, high_price AS high, low_price AS low, close_price AS close,
                  open_interest AS oi, chg_in_oi AS chg FROM fno_bhavcopy
           WHERE symbol = ? AND instrument = 'FUTIDX' AND trade_date BETWEEN ? AND ?""", [symbol, start, day])
    opt = query_dataframe(
        """SELECT expiry_date AS expiry, strike_price AS K, option_type AS side, open_interest AS oi
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = 'OPTIDX' AND trade_date = ?
             AND open_interest > 0""", [symbol, day])
    if fut.empty:
        return {}
    for d, c in ((fut, "trade_date"), (fut, "expiry"), (opt, "expiry")):
        d[c] = pd.to_datetime(d[c]).astype("datetime64[ns]")
    return rows(day, fut, opt, ob._spot_frame(symbol, start, day), lot, lots)
