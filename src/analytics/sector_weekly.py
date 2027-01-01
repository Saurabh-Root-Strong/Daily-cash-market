"""
Sector Performance: one sector or subsector week by week, and one week day by day.

Every row is what the page's own row said after that session's close: the same builders (sector_stance.board,
cash_lean, delivery_stance, sector_fno.board), fed only this row's stocks, with that day's weights and that day's
percentage fits. A week runs from one Nifty expiry to the next, as on the F&O tables (expiry_week.py; Monday to Sunday
until 1 Jan 2027). Its row is its LAST session's reading, so a back date set to that day shows the same row; the
week's price move is the only sum. Options are read per day by queries.py (options_stance.positions_days).
Only data up to a row's own day is in that row (tests/test_sector_weekly.py). Which stocks belong to a sector is
today's map on every date, as on the page.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import cash_lean as cl
from src.analytics import delivery_stance as ds
from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import index_weekly as iw
from src.analytics import player_weekly as pw
from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst
from src.analytics.bucket_weekly import total

SHOW_WEEKS = iw.SHOW_WEEKS
MIN_FIT = {"sector": sst.MIN_NAMES, "sub": sst.SUB_MIN_FIT_NAMES}
MIN_THIN = {"sector": sst.MIN_NAMES, "sub": sst.SUB_MIN_NAMES}


def key_of(sector: str, sub: str = "") -> str:
    """The row's name in the page's tables: 'IT', or 'IT › IT services' for a subsector."""
    return f"{sector}{sst.SEP}{sub}" if sub else sector


def sessions(days, day: date, weeks: int = SHOW_WEEKS) -> list:
    """[[the sessions of one week, oldest first], ...] newest week first, up to `day`."""
    d = pd.DatetimeIndex(sorted(pd.DatetimeIndex(days).unique()))
    d = d[(d <= pd.Timestamp(day)) & (d > pd.Timestamp(day) - timedelta(days=7 * weeks + 7))]
    got = [[x.date() for x in g] for _, g in pd.Series(d, index=d).groupby(iw.week_to(d))]
    return got[::-1][:weeks]


def settled(fut: Optional[pd.DataFrame]) -> set:
    """The days on which the monthly stock contracts settled."""
    if fut is None or fut.empty:
        return set()
    n = fut[fut["slot"] == "all"]
    x = n["settle"].astype(bool).groupby(n["trade_date"]).mean()
    return {t.date() for t in x.index[x > 0.5]}


def models(panel: pd.DataFrame, lean: tuple, teach: dict, fut: Optional[pd.DataFrame], days, level: str) -> dict:
    """{day: {"stance", "lean", "dlv", "fut": the four percentage fits as the page has them that day}}. The same for every
    sector, so they are worked out once per day. `lean` = (cash_lean frame, baskets that may teach)."""
    f, ok = lean
    may = ok.reindex(index=f["side"].index, columns=f["side"].columns).fillna(False).astype(bool)
    f = {k: f[k] for k in ("side", "head", "keep")} | {"held2": f["held2"].where(may)}
    a = sst.pressure_models(panel, days, MIN_FIT[level])
    b = fs.pressure_models(fut, days) if fut is not None and len(fut) else {}
    return {d: {"stance": a[d][0], "lean": cl.model(f, d), "dlv": ds.model(teach, d), "fut": b.get(d, (None, 0))[0]}
            for d in days}


def readings(panel: pd.DataFrame, stocks: pd.DataFrame, lean: dict, dlv: dict, days, fits: dict, sector: str,
             sub: str = "") -> dict:
    """{day: {"row": the board's row, "nd": next 1-2 days, "dlv": delivery stance}}. `panel` and `stocks` = this row's
    own; `lean`, `dlv` = the level's frames."""
    key, level = key_of(sector, sub), "sub" if sub else "sector"
    lean = {k: v[[key]] for k, v in lean.items() if key in v}
    dlv = {k: v[[key]] for k, v in dlv.items() if key in v}
    out = {}
    for d in days:
        t = pd.Timestamp(d)
        near = stocks[(stocks["trade_date"] <= t) & (stocks["trade_date"] > t - timedelta(days=2 * sst.MOM_N + 14))]
        b = sst.board(panel, near, d, fits[d]["stance"], level=level, parent=sector if sub else None, min_n=MIN_THIN[level])
        ok = len(b) and b["trade_date"].iloc[0] == t
        out[d] = {"row": b.iloc[0].to_dict() if ok else None,
                  "nd": cl.reads(lean, d, fits[d]["lean"]).get(key) if lean else None,
                  "dlv": ds.reads(dlv, d, fits[d]["dlv"]).get(key) if dlv else None}
    return out


def futures(fut: Optional[pd.DataFrame], stocks: pd.DataFrame, names: dict, days, fits: dict, sector: str, sub: str = "",
            latest: Optional[date] = None) -> dict:
    """{day: the page's futures read (queries.cached_sector_fno), this row's part of it}; {} on a day without F&O."""
    out: dict = {d: {} for d in days}
    live = [d for d in days if pd.Timestamp(d) >= sf.FIRST and (latest is None or d <= latest)]
    if fut is None or fut.empty or not live:
        return out
    level = "sub" if sub else "sector"
    on = fut[fut["trade_date"].isin(pd.to_datetime(live)) & fut["slot"].isin(xs.SLOTS)]
    exp = {d: {str(s): g["expiry"].mode().iloc[0] for s, g in x.groupby("slot", observed=True) if g["expiry"].notna().any()}
           for d, x in on.groupby("trade_date")}
    own = set(stocks["symbol"].astype(str))
    mine = fut[fut["symbol"].isin([s for s in fut["symbol"].unique() if names.get(str(s), str(s)) in own])]
    grps = {d: sf.groups(stocks, d, level) for d in live}
    got = sf.board_days(mine, grps, stocks, names, {d: fits[d]["fut"] for d in live})
    from src.analytics.fno_turns import pressures
    for d in live:
        if not exp.get(pd.Timestamp(d)):
            continue
        rows, r = sf.month_rows(mine, d, names), got[d]
        page = dict(zip(rows["fut"], rows["symbol"]))
        press = {}
        if any(x["single"] for x in r.values()):             # a row that is one stock shows that stock's own months
            pr = pressures(mine, d, fits[d]["fut"], list(page))
            press = {(page[str(x.symbol)], s): float(v) for x in pr.itertuples()
                     for s, v in (("near", x.p_near), ("next", x.p_next)) if pd.notna(v)}
        out[d] = {level: r, "stock": {(x.symbol, x.slot): (x.stance, x.expiry) for x in rows.itertuples()},
                  "press": press, "exp": exp[pd.Timestamp(d)], "fut": dict(zip(rows["symbol"], rows["fut"]))}
    return out


def members(f: dict, sector: str, sub: str = "") -> list:
    """The row's stocks with F&O on the day of the futures read `f`."""
    r = f.get("sub", {}).get((sector, sub)) if sub else f.get("sector", {}).get(sector)
    return list((r or {}).get("members") or {})


def weeks(panel: pd.DataFrame, day: date, n: int = SHOW_WEEKS, settle: Optional[set] = None) -> tuple:
    """(week rows newest first, {day: the row's price move}) from this row's own panel."""
    wk = sessions(panel["trade_date"], day, n)
    r = dict(zip(panel["trade_date"], panel["ret1"].astype("float64")))
    ret = {d: float(r.get(pd.Timestamp(d), np.nan)) for w in wk for d in w}
    rows = []
    for i, w in enumerate(wk):
        s = iw.bounds(w[-1])
        k = s | {"end": w[-1], "days": w, "open": i == 0 and pw._week_open(pd.Timestamp(w[-1]), s["to"]), "gap": False,
             "expiry": any(d in (settle or ()) for d in w), "ret": total([ret[d] for d in w])}
        rows.append(k | iw.no_session(s["from"], s["to"], set(w), k["open"], w[-1]))
    return rows, ret
