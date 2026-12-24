"""Sector Performance's 'Next 1-2 days': the page's trend rule on the last 5 sessions of its own cash prices."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import cash_lean as cl
from src.dashboard.views import index_performance as ip
from src.dashboard.views import sector_stance_board as sb

DAYS = pd.bdate_range("2024-01-01", periods=500)
DAY = DAYS[-1]


def _ret(last5, n=500, seed=0) -> pd.DataFrame:
    r = np.random.default_rng(seed).normal(0, .01, n)
    r[-5:] = last5
    return pd.DataFrame({"A": r}, index=DAYS[-n:])


def _word(ret, day=DAY):
    return cl.reads(cl.frame(ret), day, None)["A"]["word"]


@pytest.mark.parametrize("last5,word", [([.01] * 5, "long"), ([-.01] * 5, "short"), ([.01, -.01, .01, -.01, 0], "flat")])
def test_words(last5, word):
    assert _word(_ret(last5)) == word


def test_only_the_last_five_sessions_set_the_side():
    r = _ret([-.01] * 5)
    r.iloc[-26:-5] = .02                                   # a strong month before a weak week
    assert _word(r) == "short"


def test_a_row_that_rose_never_reads_short():
    r = _ret([.004] * 5)
    r.iloc[:-5] += .01                                     # its usual 5 sessions are +5%: +2% is still up
    assert _word(r) in ("long", "flat")


def test_not_read():
    assert _word(_ret([.01] * 5, n=100)) == "no data"      # too new
    assert _word(_ret([.01, np.nan, np.nan, .01, .01])) == "no data"
    assert _word(_ret([.01, np.nan, .01, .01, .01])) == "long"             # one corporate-action day
    assert _word(_ret([0] * 5) * 0) == "no data"           # a price that never moved has no usual size
    assert cl.reads(cl.frame(_ret([.01] * 5)), DAY + pd.Timedelta(days=1), None) == {}


def _many(k=12):
    return pd.DataFrame({f"S{i}": _ret([.01] * 5, seed=i)["A"] for i in range(k)})


def test_a_past_date_never_sees_later_sessions(monkeypatch):
    a, d = _many(), DAYS[400]
    b = a.copy()
    b.loc[b.index > d] *= -9
    fa, fb = cl.frame(a), cl.frame(b)
    ca, cb = cl.model(fa, d), cl.model(fb, d)
    assert ca is not None and np.allclose(ca, cb)
    assert cl.reads(fa, d, ca) == cl.reads(fb, d, cb)


def test_percentage_learns_what_lasts():
    f = cl.frame(_many(30))
    c = cl.model(f, DAY)
    assert c[2] > 0                                        # the sessions that stay in the window carry the side
    assert cl.press(1.0, 3.0, c) > .8 > cl.press(.1, -1.0, c)
    assert np.isnan(cl.press(1.0, 1.0, None)) and cl.model(f, DAYS[1]) is None


def test_table_column_comes_from_cash_and_survives_a_failure(monkeypatch):
    t = pd.DataFrame({"sector": ["IT", "New"]})
    seen = {}
    monkeypatch.setattr(sb, "cached_sector_stance_latest", lambda: date(2026, 12, 23))
    monkeypatch.setattr(sb, "cached_cash_next", lambda *a: seen.update(a=a) or {"IT": {"word": "short", "press": .4}})
    assert list(sb._with_next(t, "stock", date(2026, 12, 22), "S", "x")["_nd"]) == [["F▼ SHORT", "P40%"], ["F—"]]
    assert seen["a"][2:] == ("stock", "S", "x")
    monkeypatch.setattr(sb, "cached_cash_next", lambda *a: 1 / 0)
    assert list(sb._with_next(t, "sector", date(2026, 12, 22))["_nd"]) == [["F—"], ["F—"]]
    assert ip.ND in sb._HELP and "Futures and options are not in it" in sb._STK_HELP[ip.ND]
