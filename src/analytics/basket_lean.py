"""
F&O sectors tab, 'Next 1-2 days': the last 5 sessions of a sector's stock FUTURES, price and positions.

  side  the basket's 5-session futures move against its own usual 5-session move (cash_lean's rule, the +-0.25 sigma
        FLAT band of Trend stance): LONG, SHORT or FLAT
  kind  who is behind it, from open interest against its usual path at that point of the expiry cycle:
          price up    positions rising  new longs     falling  shorts closing
          price down  positions rising  new shorts    falling  longs closing
          positions inside OI_DEAD      positions steady

Until the 23 Dec 2026 audit steady positions turned the SIDE into FLAT. Open interest never picks between LONG and
SHORT, so that only blanked real moves: 49% of FLAT rows had moved over 0.5 sigma, 26% over 1 sigma.

Members and weights are the day's own, fixed for the whole window. A session without futures (a stock new to F&O)
takes the stock's adjusted cash return, as Trend stance does. A stock leaving F&O sees its open interest run to
nothing (log change -3): each member's change counts at most OI_CAP. scripts/study_basket_lean.py tested what follows.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import cash_lean as cl
from src.analytics.index_stance import QUORUM, W_QUORUM

MIN_STOCKS = 2
OI_DEAD = 0.015         # averaging halves a stock's change (median 3.7% v 7.0%): half the single-stock cut of 3%
OI_CAP = 0.40           # about the 1st / 99th percentile of a stock's 5-session change
WINDOW = cl.Z_WIN + cl.N + 5
# scripts/study_basket_lean.py, 23 Dec 2026, 6,378 sector readings 2023-26. LASTING: fitted on the F&O stocks' own rows,
# AUC .82 (.80-.85 every year), said -> held within 2 points (the old rule: .71, top band 7 high). DIRECTION: 12 cells,
# none reaches t 2: LONG minus SHORT next 2 sessions +11bp t +1.6, whoever is behind the move (+9 / +20 / +10bp).
STUDY = dict(rows=6378, dates=327, hit2=0.504, ls2=11.3, t2=1.6, auc=0.82,
             bands=(("80% +", 90), ("65–80%", 73), ("50–65%", 59), ("35–50%", 41), ("under 35%", 21)))
KIND = {(1, 1): "new longs", (1, -1): "shorts closing", (-1, 1): "new shorts", (-1, -1): "longs closing"}
STEADY = "positions steady"


def wide(lf: Optional[pd.DataFrame], cash: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """Session x stock tables from futures_stance.lean_frame and get_cash: {"ret", "oi5", "days"}; `days` = the
    sessions with futures on file."""
    if lf is None or lf.empty:
        return None
    a = lf[lf["inst"] == "FUTSTK"]
    if a.empty:
        return None
    a = a.assign(symbol=a["symbol"].astype(str))
    ret, oi = (a.pivot(index="trade_date", columns="symbol", values=c).astype("float64") for c in ("ret1", "oi5"))
    days = ret.index
    if cash is not None and len(cash):
        c = cash.assign(symbol=cash["symbol"].astype(str))
        c = c[c["symbol"].isin(ret.columns) & (c["trade_date"] <= days.max())]
        c = c.drop_duplicates(["symbol", "trade_date"], keep="last").pivot(index="trade_date", columns="symbol", values="r")
        ret = ret.combine_first(c.astype("float64")).reindex(columns=oi.columns)
    return {"ret": ret, "oi5": oi.clip(-OI_CAP, OI_CAP).reindex(ret.index), "days": days}


def _mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean per session of the members that have a number; NaN under the quorum of members or weight."""
    ok = np.isfinite(x)
    ww = np.where(ok, w, 0.0).sum(axis=1)
    m = np.divide(np.where(ok, x, 0.0) @ w, ww, out=np.full(len(x), np.nan), where=ww > 0)
    need = max(MIN_STOCKS, int(np.ceil(QUORUM * x.shape[1])))
    m[(ok.sum(axis=1) < need) | (ww < W_QUORUM * w.sum())] = np.nan
    return m


def tables(wd: Optional[dict], baskets: dict, day) -> tuple:
    """(daily returns, 5-session position changes), session x basket, for the WINDOW up to `day`. `baskets` =
    {name: {stock: weight}}. Empty when `day` has no futures file."""
    day = pd.Timestamp(day)
    if not wd or day not in wd["days"]:
        return pd.DataFrame(), pd.DataFrame()
    j = wd["ret"].index.get_loc(day)
    ix = wd["ret"].index[max(0, j - WINDOW + 1): j + 1]
    r, o = {}, {}
    for k, weights in baskets.items():
        mem = [s for s, v in weights.items() if s in wd["ret"].columns and np.isfinite(v) and v > 0]
        if len(mem) < MIN_STOCKS:
            continue
        w = np.array([float(weights[s]) for s in mem])
        r[k], o[k] = (_mean(wd[c].loc[ix, mem].to_numpy(), w) for c in ("ret", "oi5"))
    return pd.DataFrame(r, index=ix), pd.DataFrame(o, index=ix)


def kind(side: float, oi5: float) -> str:
    """'' for a FLAT row, or when too few members have a usual path yet."""
    if not side or not np.isfinite(side) or not np.isfinite(oi5):
        return ""
    return STEADY if abs(oi5) <= OI_DEAD else KIND[(int(side), int(np.sign(oi5)))]


def reads(wd: Optional[dict], baskets: dict, day, model=None) -> dict:
    """{name: {word: long / short / flat / no data, kind, press, m5, z5, oi5}} on `day`. press = the chance the same
    side still shows 2 sessions on (cash_lean.model), not a price odds."""
    r, o = tables(wd, baskets, day)
    got = cl.reads(cl.frame(r), day, model) if len(r.columns) else {}
    for k, x in got.items():
        if x["word"] != "no data":
            v = float(o[k].iloc[-1])
            x.update(oi5=v, kind=kind({"long": 1, "short": -1}.get(x["word"], 0), v))
    return {k: got.get(k, {"word": "no data"}) for k in baskets}
