"""
Sector Performance's 'Next 1-2 days' column: the page's OWN trend rule on the last 5 sessions.

Master stance reads the 21-session move of a price built from every stock of the sector in the NSE cash file.
This is the same price, same stocks, same weights, over 5 sessions: the move against the size of the group's own
usual 5-session move (trailing year), inside +-DEAD of it FLAT, else the side it moved. Zero-centred, so a row whose
price rose can never read SHORT. No futures or options go in: the F&O sectors tab reads those (basket_lean), and
this page's own near / next columns show them.

Works on session x name tables of daily returns, so one code path serves sectors, subsectors and single stocks.
scripts/study_cash_lean.py measured what follows.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.analytics.sector_stance import DEAD, Z_MIN, Z_WIN, logit_fit

N, N_MIN = 5, 4         # sessions read; fewest of them with a readable return
H = 2                   # sessions ahead the percentage is counted over
MIN_FIT = 1000
# scripts/study_cash_lean.py, 23 Dec 2026, 2018-07..2026-12. LASTING (refit each January, 2020-26, all three levels):
# AUC .83, said -> held within 5 points everywhere. DIRECTION, LONG minus SHORT against the same day's others:
#   sectors     next session +9bp t +4.1 (halves +4.0 / +1.5); where Master stance agrees +15bp t +3.9 (+3.1 / +2.4),
#               every year positive -- but 10 of the 15bp are the overnight gap, already gone at the next open;
#               open to close +5bp t +1.5. Two sessions +7bp t +1.4. Under a 20bp round trip: not a trade.
#               Re-run on the page's steadier weights (1 Jan 2027): +8bp t +3.7, +15bp t +4.1, two sessions +12bp t +2.7;
#               LASTING unchanged (AUC .83).
#   subsectors  next session +4bp t +2.9, two +3bp t +1.2. Nothing.
#   stocks      REVERSES: two sessions -8.5bp t -3.3 (against its sector); with Master stance agreeing -15bp t -4.6.
# Turnover above usual behind a sector's move: two sessions +20bp t +3.1 (+2.3 / +2.0), but its next 1 and 5 sessions
# fail in the second half (+0.6 / +0.5) and it does not show in subsectors or stocks: left out of the rule.
STUDY = dict(auc=0.83, bands={"sector": (91, 75, 57, 39, 19), "sub": (91, 73, 57, 40, 20), "stock": (90, 71, 56, 38, 18)},
             edges=("80% +", "65–80%", "50–65%", "35–50%", "under 35%"))
WORD = {1: "long", -1: "short", 0: "flat"}


def frame(ret: pd.DataFrame) -> dict:
    """{"m5", "z5", "side", "head", "keep", "held2"} as tables like `ret` (sessions down, names across).

    side  1 / -1 / 0, NaN = not read (under N_MIN returns, or under Z_MIN sessions of 5-session moves)
    head  how far past the FLAT band the move is
    keep  the three sessions that will STILL be in the window two sessions on, signed by the side: the two
          oldest drop out by then and their moves are already known
    held2 1 if the same side shows H sessions later, NaN until that is on record"""
    r = ret.astype("float64")
    m5 = r.rolling(N, min_periods=N_MIN).sum()
    sd = m5.rolling(Z_WIN, min_periods=Z_MIN).std()
    z = m5 / sd.where(sd > 1e-9)
    side = np.sign(z).where(z.abs() >= DEAD, 0.0).where(z.notna())
    keep = r.rolling(N - H, min_periods=N - H - 1).sum() / sd.where(sd > 1e-9) * side
    fut = side.shift(-H)
    return {"m5": m5, "z5": z, "side": side, "head": np.log1p((z.abs() - DEAD).clip(0, 6)), "keep": keep.clip(-6, 6),
            "held2": (fut == side).astype(float).where(fut.notna() & (side.abs() == 1))}


def model(f: dict, day, ok: Optional[pd.DataFrame] = None) -> Optional[np.ndarray]:
    """Chance-of-lasting fit on the readings whose outcome was known by `day`. `ok` = the readings that may teach
    (baskets with enough stocks). None when too few."""
    j = int(f["side"].index.searchsorted(pd.Timestamp(day), "right")) - H
    if j <= 0:
        return None
    y, a, b = (f[c].iloc[:j].to_numpy() for c in ("held2", "head", "keep"))
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    if ok is not None:
        m &= ok.reindex(index=f["side"].index, columns=f["side"].columns).iloc[:j].fillna(False).to_numpy(dtype=bool)
    if m.sum() < MIN_FIT or np.unique(y[m]).size < 2:
        return None
    c = logit_fit(np.column_stack([a[m], b[m]]), y[m])
    return c if np.all(np.isfinite(c)) else None


def press(head, keep, c: Optional[np.ndarray]):
    if c is None:
        return np.full(np.shape(head), np.nan)
    return 1.0 / (1.0 + np.exp(-np.clip(c[0] + c[1] * np.asarray(head) + c[2] * np.asarray(keep), -30, 30)))


def reads(f: dict, day, c: Optional[np.ndarray]) -> dict:
    """{name: {word, press, m5, z5}} on `day`; {} when it is not a session on record."""
    day = pd.Timestamp(day)
    if day not in f["side"].index:
        return {}
    x = {k: f[k].loc[day] for k in ("side", "head", "keep", "m5", "z5")}
    p = pd.Series(press(x["head"], x["keep"], c), index=x["side"].index)
    return {str(n): ({"word": "no data"} if not np.isfinite(s) else
                     {"word": WORD[int(s)], "press": float(p[n]) if s else np.nan, "m5": float(x["m5"][n]),
                      "z5": float(x["z5"][n])}) for n, s in x["side"].items()}
