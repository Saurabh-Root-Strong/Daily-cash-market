"""
Player stance, replayed: what the Big Players table said after a past close, and what followed.

  labels  the table's own labels (player_stance.build) read forward from that close: does each still
          show PRESS_H / SHORT_H sessions on (what 'pressure' forecast), and what did it turn into
  Nifty   the move after that close, and from the NEXT open -- the first price anyone could deal at,
          because NSE publishes the participant file in the evening
  before  how Nifty did after EARLIER sessions with the same line-up, using only outcomes already
          known on the back date

One date is one example. Every contract has two sides, so whichever way Nifty goes some player was
"right"; scripts/study_player_stance.py found no stance that called Nifty.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.analytics.big_players import PLAYER_ORDER, _load
from src.analytics.player_stance import BOOKS, PRESS_H, SHORT_H, build

FIRST = date(2018, 7, 25)            # first session with a 21-session label (the files start 1 Jan 2018)
HORIZONS = (1, SHORT_H, 5, PRESS_H, 21)
LINEUP = ("FII", "Pro", "Client")    # DII left out: a small standing hedge
MIN_TIMES = 20                       # fewer separate cases than this: no percentage


def session_on_or_before(day: date, pick: date) -> date | None:
    """The last session with a participant file on or before `pick`, from the record up to `day`."""
    got = _load(day)
    if got is None:
        return None
    idx = got[0]["FII"].index
    idx = idx[idx <= pd.Timestamp(pick)]
    return idx[-1].date() if len(idx) else None


def follow(lab: pd.Series, t0: pd.Timestamp, h: int) -> dict:
    """What became of the label shown on t0. `same` = True / False h sessions on, None = not known.

    Sessions with an unreadable file are skipped: they are neither the same label nor a change."""
    s = lab.loc[t0:]
    now, after = s.iloc[0], s.iloc[1:]
    out = {"label": now, "after": len(after), "h": h, "same": None, "on": None, "unread": False,
           "flip_n": None, "flip_to": None, "flip_on": None, "end": s.index[-1].date()}
    if now == "no data":
        return out
    turned = np.flatnonzero(((after != now) & (after != "no data")).to_numpy())
    if len(turned):
        k = int(turned[0])
        out.update(flip_n=k + 1, flip_to=after.iloc[k], flip_on=after.index[k].date())
    if len(after) >= h:
        out["on"] = after.index[h - 1].date()
        if after.iloc[h - 1] == "no data":
            out["unread"] = True
        else:
            out["same"] = bool(after.iloc[h - 1] == now)
    return out


def _apart(pos: np.ndarray, h: int) -> int:
    """How many of these sessions are at least h apart: windows that overlap are not separate cases."""
    n, last = 0, -10**9
    for p in pos:
        if p - last >= h:
            n, last = n + 1, p
    return n


def nifty_next(px: pd.DataFrame, t0: pd.Timestamp, same: pd.Series) -> list[dict]:
    """One row per horizon, plus the latest session. A horizon not reached yet has no move (None), only
    its record. `same` marks, on px's sessions, the days that showed t0's line-up (NaN = not readable that day)."""
    c, o = px["close_val"].to_numpy(), px["open_val"].to_numpy()
    i, n = px.index.get_loc(t0), len(px)
    after = n - 1 - i
    out = []
    for h in sorted({*HORIZONS, after} - {0}):
        r = {"h": h, "latest": h == after, "date": None, "close": None, "from_close": None, "from_open": None,
             "usual": None, "times": None, "up": None, "base": None, "real": False}
        if h <= after:
            r.update(date=px.index[i + h].date(), close=float(c[i + h]),
                     from_close=float(100 * (c[i + h] / c[i] - 1)), from_open=float(100 * (c[i + h] / o[i + 1] - 1)))
        if h in HORIZONS and i - h >= 0:
            # start sessions 0..i-h: every outcome below was on the screen by the close of t0
            past = 100 * (c[h:i + 1] / o[1:i - h + 2] - 1)
            if len(past) >= 120:
                r["usual"] = float(np.median(np.abs(past[-250:])))
            m = same.to_numpy(dtype=float)[:len(past)]
            hit = np.flatnonzero(m == 1)
            r["times"] = _apart(hit, h)
            if r["times"] >= MIN_TIMES:
                r["up"] = float(100 * (past[hit] > 0).mean())
                r["base"] = float(100 * (past[np.isfinite(m)] > 0).mean())
                r["real"] = bool(abs(r["up"] - r["base"]) > 200 * np.sqrt(0.25 / r["times"]))
        out.append(r)
    return out


def get_player_replay(d0: date, day: date) -> dict:
    """What followed the table of d0, up to `day`. {"error": ...} instead of raising."""
    try:
        got = _load(day)
    except Exception as exc:                                # noqa: BLE001
        return {"error": f"Could not read participant data: {exc}"}
    t0 = pd.Timestamp(d0)
    if got is None or t0 not in got[0]["FII"].index:
        return {"error": f"No participant file for {d0:%d %b %Y}."}
    wide, px, exp = got
    fr = build(wide, exp)
    now = {p: fr[p, "fut"]["stance"].loc[t0] for p in LINEUP}
    if "no data" in now.values():
        same = pd.Series(np.nan, index=px.index)
    else:
        lab = pd.DataFrame({p: fr[p, "fut"]["stance"] for p in LINEUP})
        same = lab.eq(pd.Series(now)).all(axis=1).astype(float).mask(lab.eq("no data").any(axis=1)).reindex(px.index)
    return {"d0": d0, "after": int((px.index > t0).sum()), "lineup": now, "nifty": nifty_next(px, t0, same),
            "labels": {(p, b): {"trend": follow(fr[p, b]["stance"], t0, PRESS_H),
                                "short": follow(fr[p, b]["recent"], t0, SHORT_H)}
                       for p in PLAYER_ORDER for b in BOOKS}}
