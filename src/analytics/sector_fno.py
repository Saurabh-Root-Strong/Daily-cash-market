"""
Sector Performance: each row's own stocks, read through their stock futures and options.

The page's sectors are OUR 24 (v_sector_master), not NSE's sector indices: Nifty Energy mixes Power, Oil & Gas
and Renewables, Banking spans two indices, Logistics or Telecom have none. So nothing is copied from the F&O
sectors tab by name; the SAME rule (index_stance.bucket_series, the 21-session trend rule on a basket's month
returns) runs on the row's own members:

  members  the row's stocks with a near-month future THAT session (point in time)
  weights  the ones the row's trend stance uses that day (trailing turnover, 20% cap), rescaled over them
  history  a stock's sessions before it had futures take its own adjusted cash return, as the stock-level
           rule does (futures_stance._with_cash); 45 stocks joined F&O on 29 Nov 2024 alone
  names    the page files a company under one name (sector_stance._names); futures of a stock that left F&O
           before its rename (GUJGASLTD, now GUJENERGY) are put under that name too
  options  index_stance.bucket_options with those weights ('Positions say' of each stock-month)

Under MIN_STOCKS such stocks a basket is not read: one stock is not its sector. A single-stock row is that
stock's own month row. scripts/study_sector_fno.py measures it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs

MIN_STOCKS = 2
THIN_STOCKS = 4          # sector_index.MIN_FNO: fewer than this is shown, and named as thin
FIRST = pd.Timestamp("2022-01-03")          # the F&O record starts here
KEEP = 5                                    # sessions a stock's weight outlives an unreadable day
_BACK = fs.Z_WIN + fs.MOM_N + 5             # sessions the last row of the rule can reach back to


def groups(stocks: pd.DataFrame, day, level: str = "sector") -> dict:
    """{row key: {symbol: weight}} on `day` from the page's stock frame. Keys: the sector, or
    (sector, subsector). A stock whose return or weight could not be read on just that day (POLICYBZR, 24 Sep
    2026: a 36% fall, over the page's limit for a real move) keeps its last weight of the KEEP sessions
    before: its futures still trade."""
    w = "w" if level == "sector" else "w_sub"
    day = pd.Timestamp(day)
    d = stocks[stocks["trade_date"] == day]
    v = d[w].astype(float)
    lost = d.loc[~(v > 0) & (d["r"].isna() | d["w0"].isna()), "symbol"].astype(str)
    if len(lost):
        back = stocks[(stocks["trade_date"] < day) & (stocks["trade_date"] >= day - pd.Timedelta(days=KEEP * 2))]
        back = back[back["symbol"].astype(str).isin(set(lost)) & (back[w] > 0)].sort_values("trade_date")
        last = back.assign(symbol=back["symbol"].astype(str)).drop_duplicates("symbol", keep="last").set_index("symbol")[w]
        v.loc[lost.index] = lost.map(last).astype(float).fillna(0.0)
    d, v = d[v > 0], v[v > 0]
    keys = d["sector"].astype(str) if level == "sector" else list(zip(d["sector"].astype(str), d["sub"].astype(str)))
    out: dict = {}
    for k, s, x in zip(keys, d["symbol"].astype(str), v):
        out.setdefault(k, {})[s] = float(x)
    return out


def _filed(p: pd.DataFrame, names: dict | None) -> pd.DataFrame:
    """Panel rows under the page's stock names; `fut` keeps the panel's own."""
    fut = p["symbol"].astype(str)
    p = p.assign(fut=fut, symbol=fut.map(lambda s: (names or {}).get(s, s)))
    return p.drop_duplicates(["symbol", "slot", "trade_date"], keep="last")


def month_rows(panel: pd.DataFrame, day, names: dict | None = None) -> pd.DataFrame:
    """Every stock's near and next month row on `day`: symbol (page's name), fut (panel's), slot, expiry,
    stance."""
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["symbol", "fut", "slot", "expiry", "stance"])
    p = _filed(panel[(panel["trade_date"] == pd.Timestamp(day)) & panel["slot"].isin(xs.SLOTS)], names)
    return p[["symbol", "fut", "slot", "expiry", "stance"]].astype({"slot": str, "stance": str})


def _with_cash(p: pd.DataFrame, stocks: pd.DataFrame, first, day) -> pd.DataFrame:
    """`p` (near / next rows) plus the stock's adjusted cash return on sessions it had NO futures, and on the
    first session of a stint (no futures close to compare with). Futures returns are never replaced."""
    c = stocks[(stocks["trade_date"] >= first) & (stocks["trade_date"] <= day)]
    cal = pd.DatetimeIndex(sorted(c["trade_date"].unique()))
    c = c[["symbol", "trade_date", "r"]].assign(symbol=c["symbol"].astype(str))
    c = c[c["symbol"].isin(set(p["symbol"])) & c["r"].notna()]
    has = p[["symbol", "trade_date"]].drop_duplicates()
    c = c.merge(has.assign(_f=1), on=["symbol", "trade_date"], how="left")
    c["i"] = cal.get_indexer(c["trade_date"])
    had = set(zip(has["symbol"], cal.get_indexer(has["trade_date"])))
    gone = c[c["_f"].isna()]
    start = c[c["_f"].notna() & np.array([(s, i - 1) not in had and i > 0 for s, i in zip(c["symbol"], c["i"])], dtype=bool)]
    if len(start):
        k = p.merge(start[["symbol", "trade_date", "r"]], on=["symbol", "trade_date"], how="left")
        p = p.assign(ret1=p["ret1"].astype(float).fillna(pd.Series(k["r"].to_numpy(), index=p.index)))
    if gone.empty:
        return p
    add = [gone.assign(slot=s, ret1=gone["r"], oi_dir=0.0, turn=0.0)[["symbol", "slot", "trade_date", "ret1", "oi_dir",
                                                                    "turn"]] for s in xs.SLOTS]
    return pd.concat([p.assign(slot=p["slot"].astype(str)), *add], ignore_index=True)


def board(panel: pd.DataFrame, day, grp: dict, stocks: pd.DataFrame | None = None, names: dict | None = None) -> dict:
    """{row key: {"members": {symbol: weight}, "near": stance | None, "next": ...}}: futures only.
    None = under MIN_STOCKS members that month; 'no data' = the rule could not read the basket yet.
    `stocks`: the page's stock frame, for the sessions before a member had futures."""
    day = pd.Timestamp(day)
    rows = month_rows(panel, day, names)
    if rows.empty:
        return {}
    has = {s: frozenset(rows.loc[rows["slot"] == s, "symbol"]) for s in xs.SLOTS}
    cal = panel if stocks is None else stocks
    days = pd.DatetimeIndex(sorted(cal.loc[cal["trade_date"] <= day, "trade_date"].unique()))
    first = days[-min(_BACK, len(days))]
    p = _filed(panel[(panel["trade_date"] >= first) & (panel["trade_date"] <= day) & panel["slot"].isin(xs.SLOTS)], names)
    used = {s for w in grp.values() for s in w} & has["near"]
    p = p[p["symbol"].isin(used)]
    if stocks is not None and len(p):
        p = _with_cash(p, stocks, first, day)
    by = {k: g for k, g in p.groupby("symbol", observed=True)}
    out = {}
    for key, w in grp.items():
        mem = {s: v for s, v in w.items() if s in has["near"]}
        r = {"members": mem, "single": len(w) == 1 and len(mem) == 1}
        sub = pd.concat([by[s] for s in mem]) if len(mem) >= MIN_STOCKS else None
        for slot in xs.SLOTS:
            m = tuple(s for s in mem if s in has[slot])
            r[slot] = None
            if sub is not None and len(m) >= MIN_STOCKS:
                s = xs.bucket_series(sub, m, slot, "row", {x: mem[x] for x in m})
                r[slot] = str(s["stance"].iloc[-1]) if len(s) and s["trade_date"].iloc[-1] == day else "no data"
        out[key] = r
    return out
