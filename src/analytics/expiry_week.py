"""
The week every weekly table counts in: from one Nifty expiry to the next (user, 31 Dec 2026).

Wednesday to Tuesday, and Friday to Thursday up to 28 Aug 2025, when Nifty expired on Thursdays. A holiday on the
expiry day pulls the expiry forward to the session before it, which is then the week's last one, so no list of
expiries is needed. Checked on the 265 Nifty expiries since January 2022 that were held as listed: all but one are the
last session of their week. The one: 20 Oct 2025, a Monday, with the one-hour Diwali session on the Tuesday after it.
Used by Index Performance (index_weekly.py, bucket_weekly.py), Big Players (player_weekly.py) and Sector Performance
(sector_weekly.py). Before February 2019 Nifty had no weekly expiry: the same Friday to Thursday weeks are used there.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.analytics import options_board as ob

LAST_THU = pd.Timestamp("2025-08-28")      # Nifty's last Thursday expiry; the next one was Tuesday 2 Sep 2025


def week_to(d: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The calendar day each date's week ends on: the next Tuesday (Thursday up to LAST_THU), the day itself included.
    The week of the change is short: 29 Aug to 2 Sep 2025."""
    d = pd.DatetimeIndex(d).normalize()
    return d + pd.to_timedelta((np.where(d <= LAST_THU, 3, 1) - d.weekday) % 7, unit="D")


def bounds(d) -> dict:
    """{"from", "to"}: the first and last calendar day of the week holding `d`."""
    to = week_to([pd.Timestamp(d)])[0]
    a = to - timedelta(days=6)
    return {"from": max(a, LAST_THU + timedelta(days=1)).date() if to > LAST_THU else a.date(), "to": to.date()}


def no_session(a: date, b: date, held: set, is_open: bool, last: date) -> dict:
    """{"closed": the weekdays from `a` to `b` without a session, "to_come": those still ahead of `last`}."""
    done = set(ob._session_days())                 # a back date: the sessions really held (the holiday file has gaps)
    known, off = max(done, default=last), ob._holidays()
    span = [a + timedelta(days=j) for j in range((b - a).days + 1)]
    shut = [x for x in span if x.weekday() < 5 and x not in held]
    ahead = [y for y in shut if is_open and y > last and (y in done if y <= known else y not in off)]
    return {"closed": [y for y in shut if y not in ahead], "to_come": ahead}
