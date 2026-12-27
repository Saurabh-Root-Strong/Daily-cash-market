"""
Sector Performance: each row's own stocks, read through their stock futures and options.

The page's sectors are OUR 24 (v_sector_master), not NSE's sector indices: Nifty Energy mixes Power, Oil & Gas
and Renewables, Banking spans two indices, Logistics or Telecom have none. So nothing is copied from the F&O
sectors tab by name; the SAME rule (index_stance.bucket_series, the 21-session trend rule on a basket's month
returns) runs on the row's own members:

  members  the row's stocks with a near-month future THAT session (point in time)
  weights  the ones the row's Master stance uses that day (trailing turnover, 20% cap), rescaled over them
  history  a stock's sessions before it had futures take its own adjusted cash return, as the stock-level
           rule does (futures_stance._with_cash); 45 stocks joined F&O on 29 Nov 2024 alone
  names    the page files a company under one name (sector_stance._names); futures of a stock that left F&O
           before its rename (GUJGASLTD, now GUJENERGY) are put under that name too
  options  index_stance.bucket_options with those weights ('Positions say' of each stock-month)

  pressure the futures board's model on that basket's own series (index_stance._press), as on the F&O sectors
           tab: the chance the FUTURES label is the same 10 sessions on. None on FLAT
           (scripts/study_sector_fno_pressure.py: AUC .69, calibrated within 2 points)

Under MIN_STOCKS such stocks a basket is not read: one stock is not its sector. A single-stock row is that
stock's own month row. scripts/study_sector_fno.py measures it.
"""
from __future__ import annotations

import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs

MIN_STOCKS = 2
THIN_STOCKS = 4          # sector_index.MIN_FNO: fewer than this is shown, and named as thin
FIRST = pd.Timestamp("2022-01-03")          # the F&O record starts here
KEEP = 5                                    # sessions a stock's weight outlives an unreadable day
_BACK = fs.Z_WIN + fs.MOM_N + fs.PRESS_H + 5   # sessions the rule can reach back to, PRESS_H rows before the last too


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


def covered(groups_: dict, symbols) -> dict:
    """{row key: share of the row's weight (0-1) in stocks that have futures}. Master stance reads all of the row, the
    futures columns only this part: Defence, 13 Nov 2026, LONG on two stocks outside F&O while its futures were SHORT."""
    have = set(symbols)
    return {k: sum(x for s, x in g.items() if s in have) / sum(g.values()) for k, g in groups_.items() if sum(g.values()) > 0}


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


def board(panel: pd.DataFrame, day, grp: dict, stocks: pd.DataFrame | None = None, names: dict | None = None,
          model=None) -> dict:
    """{row key: {"members": {symbol: weight}, "near": stance | None, "near_press": 0-1 | nan, "next": ...}}:
    futures only. Pressure needs `model` (fs.pressure_model on that day).
    None = under MIN_STOCKS members that month; 'no data' = the rule could not read the basket yet.
    `stocks`: the page's stock frame, for the sessions before a member had futures."""
    return board_days(panel, {day: grp}, stocks, names, {day: model})[day]


def board_days(panel: pd.DataFrame, grps: dict, stocks: pd.DataFrame | None = None, names: dict | None = None,
               models: dict | None = None) -> dict:
    """{day: board} for `grps` = {day: that day's groups}: the months' returns are put together once."""
    out: dict = {d: {} for d in grps}
    rows = {d: month_rows(panel, d, names) for d in grps}
    rows = {d: r for d, r in rows.items() if len(r)}
    if not rows:
        return out
    cal = panel if stocks is None else stocks
    days = pd.DatetimeIndex(sorted(cal["trade_date"].unique()))
    first = {}
    for d in rows:
        x = days[days <= pd.Timestamp(d)]
        first[d] = x[-min(_BACK, len(x))]
    lo, hi = min(first.values()), pd.Timestamp(max(rows))
    p = _filed(panel[(panel["trade_date"] >= lo) & (panel["trade_date"] <= hi) & panel["slot"].isin(xs.SLOTS)], names)
    used = {s for d, r in rows.items() for w in grps[d].values() for s in w} & {s for r in rows.values() for s in r["symbol"]}
    p = p[p["symbol"].isin(used)]
    if stocks is not None and len(p):
        c = stocks[(stocks["trade_date"] >= lo) & (stocks["trade_date"] <= hi)]
        p = xs.with_cash(p, c[["symbol", "trade_date", "r"]].assign(symbol=c["symbol"].astype(str)))
    for d, r in rows.items():
        t = pd.Timestamp(d)
        out[d] = _board_on(p[(p["trade_date"] >= first[d]) & (p["trade_date"] <= t)], t, grps[d], r, (models or {}).get(d))
    return out


def _board_on(p: pd.DataFrame, day: pd.Timestamp, grp: dict, rows: pd.DataFrame, model) -> dict:
    has = {s: frozenset(rows.loc[rows["slot"] == s, "symbol"]) for s in xs.SLOTS}
    by = {k: g for k, g in p.groupby("symbol", observed=True)}
    out = {}
    for key, w in grp.items():
        mem = {s: v for s, v in w.items() if s in has["near"]}
        r = {"members": mem, "single": len(w) == 1 and len(mem) == 1}
        sub = pd.concat([by[s] for s in mem]) if len(mem) >= MIN_STOCKS else None
        for slot in xs.SLOTS:
            m = tuple(s for s in mem if s in has[slot])
            r[slot], r[f"{slot}_press"] = None, float("nan")
            if sub is not None and len(m) >= MIN_STOCKS:
                s = xs.bucket_series(sub, m, slot, "row", {x: mem[x] for x in m})
                live = len(s) > 0 and s["trade_date"].iloc[-1] == day
                r[slot] = str(s["stance"].iloc[-1]) if live else "no data"
                r[f"{slot}_press"] = xs._press(s, model) if live else float("nan")
        out[key] = r
    return out
