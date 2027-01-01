"""
Index Performance: one bucket (Top 10 / Next 10 / Rest 30, an owner group, a sector's buckets) week by week, and
one week day by day.

Every row is what the page's own bucket row said after that session's close: same basket (the one in force that
day), same rule, same pressure model, one builder (index_stance.series_row). A week's row is its LAST session's
reading, so a back date set to that day shows the same row. Weeks run from expiry to expiry (index_weekly.week_to),
as in the index's own table. The week's price move is the only sum.
Options and delivery are read per day by queries.py (options_stance.positions_days, delivery_stance).
Only data up to a row's own day is in that row (tests/test_bucket_weekly.py).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import index_weekly as iw
from src.analytics import player_weekly as pw

SHOW_WEEKS = iw.SHOW_WEEKS


def kind(bucket: str) -> str:
    """'Top 10' -> 'Top': a sector's or Bank Nifty's counts move with its members ('Top 4', 'All 14'), the word stays."""
    return bucket.split(" ")[0]


def basket_on(day: date, sym: str, bucket: str, split: str = "size") -> tuple:
    """(members, weights or None) of the bucket on `day`; ((), None) when that day's cut had no such bucket."""
    m = xs.basket(day, sym, split)
    for name, mem in (m.get("buckets") or {}).items():
        if kind(name) == kind(bucket):
            return tuple(mem), (m.get("cap") or {}).get(name)
    return (), None


def sessions(panel: pd.DataFrame, day: date, weeks: int = SHOW_WEEKS) -> list:
    """[[the sessions of one week, oldest first], ...] newest week first, up to `day`. Nifty's future trades every session."""
    d = panel.loc[(panel["symbol"] == "NIFTY") & (panel["slot"] == "all") & (panel["trade_date"] <= pd.Timestamp(day))
                  & (panel["trade_date"] > pd.Timestamp(day) - timedelta(days=7 * weeks + 7)), "trade_date"]
    d = pd.DatetimeIndex(sorted(d.unique()))
    got = [[x.date() for x in g] for _, g in pd.Series(d, index=d).groupby(iw.week_to(d))]
    return got[::-1][:weeks]


def _same_basket(days, sym: str, bucket: str, split: str) -> list:
    """[(members, weights, its days)]: each different basket once."""
    out: dict = {}
    for d in days:
        mem, w = basket_on(d, sym, bucket, split)
        out.setdefault((mem, tuple(sorted(w.items())) if w else None), []).append(d)
    return [(mem, dict(w) if w else None, ds) for (mem, w), ds in out.items() if mem]


def _cut(panel: pd.DataFrame, cash: Optional[pd.DataFrame], mem: tuple) -> tuple:
    return panel[panel["symbol"].isin(mem)], None if cash is None else cash[cash["symbol"].isin(mem)]


def readings(panel: pd.DataFrame, cash: Optional[pd.DataFrame], days, sym: str, bucket: str, split: str = "size",
             models: Optional[dict] = None) -> dict:
    """{day: {"members", "weights", "near": series_row, "next": series_row}}; an unread month is {}."""
    models = models if models is not None else fs.pressure_models(panel, days)
    out = {d: {"members": (), "weights": None, "near": {}, "next": {}} for d in days}
    for mem, w, ds in _same_basket(days, sym, bucket, split):
        p, c = _cut(panel, cash, mem)
        p = p[p["trade_date"] <= pd.Timestamp(max(ds))]
        ser = {s: xs.bucket_series(p, mem, s, bucket, w, c) for s in xs.SLOTS}
        for d in ds:
            t = pd.Timestamp(d)
            out[d] = {"members": mem, "weights": w} | {
                s: xs.series_row(ser[s], p, mem, s, t, models[d][0]) if len(ser[s]) else {} for s in xs.SLOTS}
    return out


def moves(panel: pd.DataFrame, cash: Optional[pd.DataFrame], days, sym: str, bucket: str, split: str = "size") -> tuple:
    """({day: near-month move of the bucket that day, as a fraction}, {days a monthly contract settled})."""
    out, settle = {}, set()
    for mem, w, ds in _same_basket(days, sym, bucket, split):
        p, c = _cut(panel, cash, mem)
        lo, hi = pd.Timestamp(min(ds)) - timedelta(days=15), pd.Timestamp(max(ds))     # one day's mean needs no history
        p = p[(p["trade_date"] >= lo) & (p["trade_date"] <= hi)]
        c = None if c is None else c[c["trade_date"] >= lo]
        s = xs.bucket_series(p, mem, "near", bucket, w, c)
        r = dict(zip(s["trade_date"], s["ret1"])) if len(s) else {}
        out |= {d: float(r.get(pd.Timestamp(d), np.nan)) for d in ds}
        n = p[p["slot"] == "all"]
        ended = n["settle"].astype(bool).groupby(n["trade_date"]).mean() if len(n) else pd.Series(dtype=float)
        settle |= {d for d in ds if ended.get(pd.Timestamp(d), 0) > 0.5}
    return out, settle


def total(rets: list) -> Optional[float]:
    """The days' moves compounded, None when no day was read."""
    r = [x for x in rets if x is not None and np.isfinite(x)]
    return float(np.prod([1 + x for x in r]) - 1) if r else None


def get_bucket_weekly(day: date, sym: str, bucket: str, split: str, panel: pd.DataFrame,
                      cash: Optional[pd.DataFrame], weeks: int = SHOW_WEEKS) -> dict:
    """{"weeks": newest first, "read": readings at each week's last session, "ret": {day: move}}."""
    wk = sessions(panel, day, weeks)
    if not wk:
        return {"weeks": [], "read": {}, "ret": {}}
    alld = [d for w in wk for d in w]
    ret, settle = moves(panel, cash, alld, sym, bucket, split)
    rows = []
    for i, w in enumerate(wk):
        s = iw.bounds(w[-1])
        k = s | {"end": w[-1], "days": w, "open": i == 0 and pw._week_open(pd.Timestamp(w[-1]), s["to"]), "gap": False,
             "expiry": any(d in settle for d in w), "ret": total([ret.get(d) for d in w])}
        rows.append(k | iw.no_session(s["from"], s["to"], set(w), k["open"], w[-1]))
    return {"weeks": rows, "ret": ret, "read": readings(panel, cash, [k["end"] for k in rows], sym, bucket, split)}
