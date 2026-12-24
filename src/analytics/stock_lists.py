"""
Sector Performance's 'Stocks shown' option: which stocks a list names, as of a session.

  F&O        stocks with open stock futures in that session's F&O file (point in time: a stock counts from the day it
             entered F&O until it left). A session whose file is not in yet takes the newest one of the GAP days before.
  Nifty 500  NSE's constituents feed, saved each night from 24 Dec 2026 (index_weights, code N500). The newest list on
             or before the session; an earlier session takes the first list saved, and says so.

Names come back as Sector Performance files them (sector_stance._names chains renames). It only picks rows of the stock
list: no sector, subsector or stock number is computed from it.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from src.data.repository import query_dataframe

FNO, N500 = "F&O", "Nifty 500"
GAP = 10                # calendar days back for an F&O file not loaded yet
FRESH = 7               # calendar days a Nifty 500 list may be away from the session before the page says so


def _filed(symbols) -> frozenset:
    from src.analytics.sector_stance import _names
    n = _names()
    return frozenset(n.get(str(s), str(s)) for s in symbols)


def fno(day) -> tuple:
    d = pd.Timestamp(day)
    q = query_dataframe(
        """SELECT trade_date d, symbol FROM fno_bhavcopy WHERE instrument = 'FUTSTK' AND trade_date BETWEEN ? AND ?
           GROUP BY 1, 2 HAVING SUM(open_interest) > 0""", [(d - pd.Timedelta(days=GAP)).date(), d.date()])
    if q.empty:
        first = query_dataframe("SELECT MIN(trade_date) d FROM fno_bhavcopy WHERE instrument = 'FUTSTK'", [])["d"].iloc[0]
        old = pd.notna(first) and d < pd.Timestamp(first)
        return None, (f"the F&O record starts {pd.Timestamp(first):%d %b %Y}" if old else
                      f"no F&O file on record near {d:%d %b %Y}")
    q["d"] = pd.to_datetime(q["d"])
    last = q["d"].max()
    return (_filed(q.loc[q["d"] == last, "symbol"]),
            "" if last == d else f"F&O list of {last:%d %b %Y}: that day's own file is not in yet")


def nifty500(day) -> tuple:
    from src.analytics.index_weights import snapshots
    d, snaps = pd.Timestamp(day), snapshots("N500")
    if not snaps:
        return None, "no Nifty 500 list saved yet: the nightly update saves it"
    on, w = next((x for x in reversed(snaps) if x[0] <= d), snaps[0])
    far = abs((on - d).days) > FRESH
    return _filed(w), "" if not far else (
        f"Nifty 500 list of {on:%d %b %Y}, " + ("the first one saved, applied backwards" if on > d else "the newest saved"))


def members(kind: Optional[str], day) -> tuple:
    """(names or None, note). None = no filter: 'All', or the list cannot be read (the note says why)."""
    return fno(day) if kind == FNO else nifty500(day) if kind == N500 else (None, "")
