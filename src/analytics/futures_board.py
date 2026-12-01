"""
Futures board: who did what in index and stock futures, one column per session.

Sibling of options_board (same words, same layout). Traps it exists to avoid, each found on
the old Futures Analysis page (1 Dec 2026):

1. `settle_price` (yesterday's close, or worse: see options_board) was drawn as TODAY's price
   curve and used for the carry. Prices here are today's close of months that traded today.
2. The near month alone makes the monthly ROLL look like unwinding before expiry and like a
   surge after it. Build-up is judged on ALL months together; a contract that expires leaves
   both sides of the comparison, so nothing jumps when it dies.
3. "Monthly = last such weekday" dropped the 23 Nov 2026 near future (holiday-moved). Every
   listed index / stock future is monthly: no weekday rule is needed.
4. OI is in shares, volume in lots. Everything leaves here in contracts.
5. "OI build-up history" plotted traded VALUE. It is OI here.
6. Basis against the index close mixes two clocks: since 3 Aug 2026 the index close is an
   auction price. Carry is measured between two futures months, which trade together.
7. A split / bonus changes the units of price and OI: history starts at the ex-date.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob
from src.data.repository import query_dataframe

__all__ = ["get_futures_universe", "get_futures_board", "get_stock_futures_scan", "prepare_months",
           "totals", "months_today", "roll_curve", "cycle_read", "oi_rank", "state_of"]

LOOKBACK_DAYS = 140
ROLL_SESSIONS = 5         # this close to expiry, near-out with next-in is the roll
OI_FLOOR = 0.005          # total OI change under 0.5% = quiet
MIN_LOTS = 10             # ... and never under 10 contracts (a 12-contract month 'builds' on 1)
PX_FLOOR = 0.0005         # price change under 0.05% = the side cannot be told
RANK_N, RANK_MIN, RANK_HOT = 60, 30, 0.95
ROLL_EXPIRIES = 8

# Index, expiry day: positions settle at the bell, so holders open the next month WITHOUT closing
# the old one and the two are counted together. Measured 2022-26, 59 expiries: total OI 'rose'
# on 92% of them (median +7.7% Nifty, +4.3% Bank) against 60% on other days. Not a view.
SETTLE = "Roll"
CYCLES = 8

_LEAN = {"Long build-up": 1, "Short covering": 1, "Short build-up": -1, "Long unwinding": -1}


def state_of(d_px, d_oi, px, oi) -> str:
    """Price x OI. Quiet first (no position change worth naming), then a flat price."""
    if any(v is None or pd.isna(v) for v in (d_oi, oi)) or max(oi, oi - d_oi) <= 0:
        return "Unclear"
    if abs(d_oi) < max(OI_FLOOR * max(oi, oi - d_oi), MIN_LOTS):
        return "Quiet"
    if any(v is None or pd.isna(v) for v in (d_px, px)) or px <= 0 or abs(d_px) < PX_FLOOR * px:
        return "Unclear"
    if d_oi > 0:
        return "Long build-up" if d_px > 0 else "Short build-up"
    return "Short covering" if d_px > 0 else "Long unwinding"


def lean_of(state: str) -> int:
    return _LEAN.get(state, 0)


def _inst(symbol: str, day) -> str:
    if symbol in ob.INDEX_NAME:
        return "FUTIDX"
    d = query_dataframe("""SELECT COUNT(*) n FROM fno_bhavcopy WHERE trade_date = ? AND symbol = ?
                           AND instrument = 'FUTIDX'""", [ob._as_date(day), symbol])
    return "FUTIDX" if not d.empty and int(d["n"].iloc[0] or 0) else "FUTSTK"


def prepare_months(raw: pd.DataFrame, lot: Optional[int], sessions=None) -> pd.DataFrame:
    """Long frame, one row per session x month, OI and volume in contracts.

    d_oi compares the month with its own previous session; a month listed today counts all its
    OI as new. d_px needs a trade on both days."""
    cols = ["trade_date", "expiry", "px", "d_px", "vol", "oi", "d_oi"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    r = raw.copy()
    for c in ("trade_date", "expiry_date"):
        r[c] = pd.to_datetime(r[c]).astype("datetime64[ns]")
    for c in ("close_price", "contracts", "open_interest", "chg_in_oi"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    r = r[r["expiry_date"] >= r["trade_date"]]
    r = r.drop_duplicates(["trade_date", "expiry_date"], keep="last")
    r = r.sort_values(["expiry_date", "trade_date"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted({*pd.to_datetime(sessions if sessions is not None else []),
                                    *r["trade_date"]})).astype("datetime64[ns]")
    before = pd.Series(days, index=days).shift()
    g = r.groupby("expiry_date", sort=False)
    prev_day = r["trade_date"].map(before)
    adj = g["trade_date"].shift().notna() & (g["trade_date"].shift() == prev_day)
    size = float(lot or 1)
    vol = r["contracts"].fillna(0.0)
    px = r["close_price"].where((vol > 0) & (r["close_price"] > 0))
    px0 = g["close_price"].shift().where(adj & (g["contracts"].shift() > 0)
                                         & (g["close_price"].shift() > 0))
    d_oi = (r["open_interest"] - g["open_interest"].shift()).where(adj, r["chg_in_oi"])
    # the window's first session has nothing to compare with
    d_oi = d_oi.where(r["trade_date"] > r["trade_date"].min())
    return pd.DataFrame({"trade_date": r["trade_date"], "expiry": r["expiry_date"], "px": px,
                         "d_px": px - px0, "vol": vol, "oi": r["open_interest"].fillna(0.0) / size,
                         "d_oi": d_oi / size})


def _carry(m: pd.DataFrame) -> tuple:
    """(points, % a year) between the two nearest months that traded and do not expire today."""
    t = m[(m["expiry"] > m["trade_date"]) & m["px"].notna()].sort_values("expiry")
    if len(t) < 2:
        return np.nan, np.nan
    a, b = t.iloc[0], t.iloc[1]
    days = (b["expiry"] - a["expiry"]).days
    return float(b["px"] - a["px"]), float((b["px"] / a["px"] - 1) * 36500 / days)


def totals(months: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """One row per session, all months together. The price is the nearest month that does not
    expire that day, so price and its change always belong to one contract."""
    out = []
    for d, m in months.groupby("trade_date"):
        live = m[m["expiry"] > d].sort_values("expiry")
        n = (live if len(live) else m.sort_values("expiry")).iloc[0]
        s = spot.loc[d] if d in spot.index else None
        pts, ann = _carry(m)
        oi, near_all = float(m["oi"].sum()), m.sort_values("expiry").iloc[0]
        sp = float(s["close"]) if s is not None else np.nan
        days = (n["expiry"] - d).days
        basis = float(n["px"]) - sp
        ok = np.isfinite(basis) and abs(basis) < ob.SPOT_FUT_TOL * sp
        d_oi = float(m["d_oi"].sum()) if m["d_oi"].notna().any() else np.nan
        out.append(dict(
            trade_date=d, spot=sp, spot_ok=ok or not np.isfinite(basis),
            open=float(s["open"]) if s is not None else np.nan,
            high=float(s["high"]) if s is not None else np.nan,
            low=float(s["low"]) if s is not None else np.nan,
            prev=float(s["prev"]) if s is not None else np.nan,
            expiry=n["expiry"], px=float(n["px"]), d_px=float(n["d_px"]), oi=oi, d_oi=d_oi,
            vol=float(m["vol"].sum()), carry_pts=pts, carry=ann,
            basis=basis if ok else np.nan,
            basis_ann=basis / sp * 36500 / days if ok and days >= 5 else np.nan,
            first_expiry=near_all["expiry"],
            rolled=1 - float(near_all["oi"]) / oi if oi > 0 else np.nan))
    h = pd.DataFrame(out)
    if h.empty:
        return h
    h["state"] = [state_of(a, b, c, e) for a, b, c, e in zip(h["d_px"], h["d_oi"], h["px"], h["oi"])]
    h["lean"] = h["state"].map(_LEAN).fillna(0).astype(int)
    h["d_oi_pct"] = 100 * h["d_oi"] / (h["oi"] - h["d_oi"]).where(lambda x: x > 0)
    return h


def session_states(months: pd.DataFrame, spot: pd.DataFrame, inst: str) -> pd.DataFrame:
    """totals() plus the expiry-day rule: an index's settlement session has no word."""
    h = totals(months, spot)
    if h.empty:
        return pd.DataFrame(columns=["trade_date", "state", "lean", "d_px", "d_oi", "oi", "is_expiry"])
    h["is_expiry"] = h["first_expiry"] == h["trade_date"]
    k = h["is_expiry"] & (inst in ("FUTIDX", "OPTIDX"))
    h.loc[k, "state"], h.loc[k, "lean"] = SETTLE, 0
    return h


def months_today(months: pd.DataFrame, day, spot, symbol_left=ob.sessions_left) -> pd.DataFrame:
    """One row per listed month on `day`: price, change, basis, OI, share, who."""
    m = months[months["trade_date"] == ob._day(day)].sort_values("expiry").reset_index(drop=True)
    if m.empty:
        return m
    m["left"] = [symbol_left(day, e) for e in m["expiry"]]
    m["share"] = m["oi"] / m["oi"].sum() if m["oi"].sum() > 0 else np.nan
    m["d_px_pct"] = 100 * m["d_px"] / (m["px"] - m["d_px"])
    b = m["px"] - (spot if spot is not None else np.nan)
    m["basis"] = b.where(b.abs() < ob.SPOT_FUT_TOL * (spot or np.nan))
    m["state"] = [state_of(a, c, e, f) for a, c, e, f in zip(m["d_px"], m["d_oi"], m["px"], m["oi"])]
    # the roll: near month emptying while the next fills, in the last sessions before expiry
    if len(m) > 1 and m["left"].iloc[0] <= ROLL_SESSIONS:
        a, c = m["d_oi"].iloc[0], m["d_oi"].iloc[1]
        if a < 0 < c:
            m.loc[[0, 1], "state"] = "Roll"
    m["lean"] = m["state"].map(_LEAN).fillna(0).astype(int)
    return m


def month_states(months: pd.DataFrame, days, n: int = 3) -> pd.DataFrame:
    """months_today for every session shown, nearest `n` months each, keyed by expiry."""
    cal = sorted(months["trade_date"].unique())
    parts = []
    for d in days:
        def left(_, e, d=d):
            later = [x for x in cal if d < x <= e]
            return len(later) if cal and e <= cal[-1] else len([x for x in cal if x > d]) + \
                ob.sessions_left(cal[-1], e)
        m = months_today(months, d, None, left)
        if len(m):
            parts.append(m[m["expiry"] >= d].head(n).assign(rank=range(min(n, len(m)))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def oi_rank(hist: pd.DataFrame) -> float:
    """Share of the previous 60 sessions whose |total OI change %| was smaller than today's."""
    if bool(hist["is_expiry"].iloc[-1]):
        return np.nan            # expiry day holds the old position and its roll side by side
    x = hist.loc[~hist["is_expiry"], "d_oi_pct"].abs()
    past = x.iloc[:-1].dropna().tail(RANK_N)
    if len(past) < RANK_MIN or pd.isna(x.iloc[-1]):
        return np.nan
    return float((past < x.iloc[-1]).mean())


def usual_growth(all_months: pd.DataFrame, day, k: int, n: int = CYCLES) -> float:
    """Median % growth of total OI over the first `k` sessions of the last `n` finished cycles.
    Index OI climbs through every cycle and falls at expiry, so 'up 6%' alone is no build-up."""
    tot = all_months.groupby("trade_date")["oi"].sum()
    chg = all_months.groupby("trade_date")["d_oi"].sum(min_count=1)
    days = [d for d in sorted(tot.index) if d < ob._day(day)]
    exp = [e for e in sorted(all_months["expiry"].unique()) if e in tot.index and e < ob._day(day)]
    out = []
    for a, b in zip(exp[:-1], exp[1:]):
        cyc = [d for d in days if a < d < b][:k]
        if len(cyc) < k or chg.reindex(cyc).isna().any():
            continue
        base = tot[cyc[0]] - chg[cyc[0]]
        if base > 0:
            out.append(100 * chg.reindex(cyc).sum() / base)
    return float(np.median(out[-n:])) if len(out) >= 4 else np.nan


def cycle_read(hist: pd.DataFrame, start, usual: float = np.nan) -> dict:
    """Price and OI since the close of the previous expiry: the cycle so far in one word.

    OI is the sum of the daily changes, so contracts that expired inside the window do not
    fake an unwinding; price is the underlying's, so no contract switch is in it. An index's
    expiry session is left out (see SETTLE). The word judges OI against the `usual` growth of
    earlier cycles at the same point when that is known."""
    h = hist[hist["trade_date"] >= ob._day(start)] if start is not None else hist.iloc[:0]
    if "is_expiry" in h and len(h) and bool(h["is_expiry"].iloc[-1]) and h["state"].iloc[-1] == SETTLE:
        h = h.iloc[:-1]
    if h.empty or h["d_oi"].isna().any():
        return {}
    base = h["oi"].iloc[0] - h["d_oi"].iloc[0]
    p0, p1 = h["prev"].iloc[0], h["spot"].iloc[-1]
    if not (base > 0) or not (p0 > 0) or not np.isfinite(p1):
        return {}
    d = float(h["d_oi"].sum())
    return dict(sessions=len(h), start=h["trade_date"].iloc[0], oi_pct=100 * d / base,
                px_pct=100 * (p1 / p0 - 1), usual=usual,
                state=state_of(p1 - p0, *((d, p1, base + d) if not np.isfinite(usual) else
                                          (d - usual / 100 * base, p1, base + d))))


def roll_curve(all_months: pd.DataFrame, day, n: int = ROLL_EXPIRIES) -> pd.DataFrame:
    """Share of OI already out of the expiring month, by sessions left, over the last `n`
    finished expiries: 20 / 50 / 80%."""
    cal = sorted(all_months["trade_date"].unique())
    pos = {d: i for i, d in enumerate(cal)}
    done = [e for e in sorted(all_months["expiry"].unique()) if e in pos and e < ob._day(day)][-n:]
    tot = all_months.groupby("trade_date")["oi"].sum()
    rows = []
    for e in done:
        mine = all_months[all_months["expiry"] == e].set_index("trade_date")["oi"]
        for k in range(0, 16):
            i = pos[e] - k
            if i < 0:
                break
            d = cal[i]
            # only while this contract is the front one
            front = all_months.loc[all_months["trade_date"] == d, "expiry"].min()
            if front == e and tot.get(d, 0) > 0 and d in mine.index:
                rows.append((k, 1 - mine[d] / tot[d]))
    r = pd.DataFrame(rows, columns=["left", "rolled"])
    if r.empty:
        return pd.DataFrame(columns=["left", "lo", "mid", "hi", "n"])
    q = r.groupby("left")["rolled"]
    return pd.DataFrame({"lo": q.quantile(.2), "mid": q.median(), "hi": q.quantile(.8),
                         "n": q.size()}).reset_index()


# ── data access ─────────────────────────────────────────────────────────────────────────
def get_futures_universe(trade_date) -> dict:
    d = query_dataframe(
        """SELECT instrument, symbol FROM fno_bhavcopy WHERE trade_date = ?
           AND instrument IN ('FUTIDX', 'FUTSTK') GROUP BY 1, 2 HAVING SUM(open_interest) > 0""",
        [ob._as_date(trade_date)])
    rank = {s: i for i, s in enumerate(ob.INDEX_ORDER)}
    idx = d.loc[d["instrument"] == "FUTIDX", "symbol"].tolist()
    return {"index": sorted(idx, key=lambda s: (rank.get(s, 99), s)),
            "stock": sorted(d.loc[d["instrument"] == "FUTSTK", "symbol"])}


def get_futures_board(trade_date, symbol: str) -> dict:
    """Everything the page draws for one underlying as of one session. {} when there is none."""
    day = ob._as_date(trade_date)
    inst = _inst(symbol, day)
    start = (ob._day(day) - pd.Timedelta(days=LOOKBACK_DAYS)).date()
    far = (ob._day(day) - pd.Timedelta(days=330)).date()      # 8 expiries for the roll curve
    adj = ob._adjustment_after(symbol, start, day) if inst == "FUTSTK" else None
    raw = query_dataframe(
        """SELECT trade_date, expiry_date, close_price, contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = ? AND trade_date >= ? AND trade_date <= ?""",
        [symbol, inst, far, day])
    if raw.empty:
        return {}
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    today = raw[raw["trade_date"] == ob._day(day)]
    if today.empty or not today["open_interest"].sum() > 0:
        return {}
    # lot of the nearest month with positions, read over its recent sessions: on a day it did
    # not trade, the divisor of one OI figure is not the lot (Nifty FPI: 8,800 for 2,200)
    front = today.loc[today["open_interest"] > 0, "expiry_date"].min()
    mine = raw[raw["expiry_date"] == front].assign(strike_price=0.0)
    if adj:                                    # the lot before a split is another lot
        mine = mine[mine["trade_date"] >= ob._day(adj)]
    mine = mine[mine["contracts"] > 0].sort_values("trade_date")
    lot = ob.infer_lot(mine.tail(5)) if len(mine) else ob.infer_lot(today.assign(strike_price=0.0))
    cal = query_dataframe("""SELECT DISTINCT trade_date FROM index_data
                             WHERE index_name = 'Nifty 50' AND trade_date BETWEEN ? AND ?""", [far, day])
    sessions = list(pd.to_datetime(cal["trade_date"])) if not cal.empty else []
    every = prepare_months(raw, lot, sessions)
    cut = ob._day(max(start, adj) if adj else start)
    months = every[every["trade_date"] >= cut].copy()
    # in old units on the ex-date itself: its change compares two different shares
    if adj:
        months.loc[months["trade_date"] == months["trade_date"].min(), ["d_oi", "d_px"]] = np.nan
    spot = ob.blank_prev(ob._spot_frame(symbol, start, day), adj)
    hist = session_states(months, spot, inst)
    past = [e for e in sorted(every["expiry"].unique()) if e < ob._day(day)
            and (every["trade_date"] == e).any()]
    prev_exp = past[-1] if past else None
    days = sorted(hist["trade_date"])
    cyc = next((d for d in days if prev_exp is None or d > prev_exp), None)
    now = hist.iloc[-1]
    mt = months_today(months, day, float(now["spot"]) if np.isfinite(now["spot"]) else None)
    return dict(symbol=symbol, inst=inst, day=day, lot=lot, months=months, hist=hist, today=mt,
                prev_expiry=prev_exp, cycle_start=cyc, cycle=cycle_read(
                    hist, cyc, usual_growth(every, day, sum(1 for d in days if cyc is not None and d >= cyc))
                    if inst == "FUTIDX" else np.nan),
                rank=oi_rank(hist), curve=pd.DataFrame(columns=["left", "lo", "mid", "hi", "n"])
                if adj else roll_curve(every, day), adjusted=adj,
                missing=[d for d in sessions if days and days[0] <= d <= ob._day(day) and d not in set(days)])


def get_stock_futures_scan(trade_date) -> pd.DataFrame:
    """One row per F&O stock: who did what today and this week, all months together."""
    day = ob._as_date(trade_date)
    ses = query_dataframe("""SELECT DISTINCT trade_date d FROM fno_bhavcopy WHERE trade_date <= ?
                             AND instrument = 'FUTSTK' ORDER BY 1 DESC LIMIT 12""", [day])
    ses = [ob._as_date(x) for x in ses["d"]]
    if not ses or ses[0] != day:
        return pd.DataFrame()
    r = query_dataframe(
        """SELECT symbol, trade_date, expiry_date, close_price, contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE instrument = 'FUTSTK' AND trade_date >= ? AND trade_date <= ?""",
        [ses[-1], day])
    r["trade_date"] = pd.to_datetime(r["trade_date"])
    spot = query_dataframe(
        """SELECT symbol, close_price c, prev_close p FROM daily_data WHERE trade_date = ?
           ORDER BY symbol, CASE series WHEN 'EQ' THEN 0 ELSE 1 END""", [day])
    spot = spot.drop_duplicates("symbol").set_index("symbol")
    ca = ob.adjustments(ses[-1], day)
    prev_day = ses[1] if len(ses) > 1 else day
    sec = query_dataframe("SELECT symbol, sector FROM v_sector_master", [])
    sec = dict(zip(sec["symbol"], sec["sector"]))
    out = []
    for sym, g in r.groupby("symbol"):
        if not (g["trade_date"] == ob._day(day)).any():
            continue
        m = prepare_months(g, None, ses)
        per = m.groupby("trade_date").agg(oi=("oi", "sum"), d_oi=("d_oi", lambda v: v.sum(min_count=1)))
        s = spot.loc[sym] if sym in spot.index else None
        sp = pd.DataFrame({c: [float(s[k]) if s is not None else np.nan] for c, k in
                           (("open", "c"), ("high", "c"), ("low", "c"), ("close", "c"), ("prev", "p"))},
                          index=[ob._day(day)])
        n = totals(m[m["trade_date"] == ob._day(day)], sp if s is not None else sp.iloc[:0]).iloc[-1]
        if not n["oi"] > 0 or not np.isfinite(n["px"]):
            continue
        adj = ca.get(sym)
        fresh = adj is not None and adj > prev_day             # ex-date today: nothing compares
        px = float(n["spot"]) if np.isfinite(n["spot"]) else float(n["px"])
        past = per["d_oi"].abs().iloc[:-1].dropna().tail(10)
        usual = float(past.median()) if len(past) >= 5 and not adj else np.nan
        k = per.tail(5)
        if len(k) < 5 or k["d_oi"].isna().any():
            k = k.iloc[:0]
        base5 = k["oi"].iloc[0] - k["d_oi"].iloc[0] if len(k) else np.nan
        st = "Unclear" if fresh else n["state"]
        note = f"split / bonus / demerger {adj:%d %b}" if adj else "" if n["spot_ok"] else "⚠ future and spot disagree"
        out.append({
            "Symbol": sym, "Sector": sec.get(sym, "—"), "Close": px,
            "Day %": 100 * (px / s["p"] - 1) if s is not None and s["p"] > 0 and not fresh else np.nan,
            "state": st, "lean": lean_of(st),
            "OI ₹ Cr": n["oi"] * px / 1e7,
            "OI change %": np.nan if fresh else n["d_oi_pct"],
            "OI 5 sessions %": 100 * k["d_oi"].sum() / base5 if len(k) == 5 and base5 > 0 and not adj else np.nan,
            "Activity ×": abs(n["d_oi"]) / usual if usual and usual > 0 else np.nan,
            "Carry % a year": n["carry"], "Basis %": 100 * n["basis"] / px if np.isfinite(n["basis"]) else np.nan,
            "Rolled %": 100 * n["rolled"], "Turnover ₹ Cr": float(
                g.loc[g["trade_date"] == ob._day(day), "value_lacs"].sum()) / 100, "Note": note})
    d = pd.DataFrame(out)
    if d.empty:
        return d
    front = min(ob._as_date(x) for x in r.loc[r["trade_date"] == ob._day(day), "expiry_date"])
    d = d.sort_values("OI ₹ Cr", ascending=False).reset_index(drop=True)
    d.attrs.update(expiry=front, left=ob.sessions_left(day, front))
    return d
