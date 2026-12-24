"""Sector Performance 'Stocks shown': the F&O / Nifty 500 list of a session, and what the stock table does with it."""
from datetime import date

import pandas as pd
import pytest

from src.analytics import index_weights as iw
from src.analytics import sector_stance as sst
from src.analytics import stock_lists as sl


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setattr(sst, "_names", lambda: {"ZOMATO": "ETERNAL"})


def _fno(monkeypatch, rows, first="2022-01-03"):
    def q(sql, args):
        if "MIN(" in sql:
            return pd.DataFrame({"d": [pd.Timestamp(first)]})
        a, b = args
        return pd.DataFrame([r for r in rows if a <= r[0] <= b], columns=["d", "symbol"])
    monkeypatch.setattr(sl, "query_dataframe", q)


def test_fno_is_that_days_list_under_todays_names(monkeypatch):
    _fno(monkeypatch, [(date(2024, 5, 6), "ZOMATO"), (date(2024, 5, 7), "ZOMATO"), (date(2024, 5, 7), "TCS")])
    assert sl.members(sl.FNO, date(2024, 5, 6)) == ({"ETERNAL"}, "")
    assert sl.members(sl.FNO, date(2024, 5, 7)) == ({"ETERNAL", "TCS"}, "")


def test_fno_file_late_or_before_the_record(monkeypatch):
    _fno(monkeypatch, [(date(2024, 5, 7), "TCS")])
    got, note = sl.members(sl.FNO, date(2024, 5, 8))
    assert got == {"TCS"} and "07 May 2024" in note
    assert sl.members(sl.FNO, date(2019, 9, 3)) == (None, "the F&O record starts 03 Jan 2022")
    assert sl.members(sl.FNO, date(2024, 7, 1))[0] is None


def test_nifty500_takes_the_newest_list_by_the_day(monkeypatch):
    a, b = (pd.Timestamp("2026-12-24"), {"ZOMATO": 1.0}), (pd.Timestamp("2027-04-01"), {"TCS": 1.0})
    monkeypatch.setattr(iw, "snapshots", lambda c: [a, b])
    assert sl.members(sl.N500, date(2026, 12, 23)) == ({"ETERNAL"}, "")
    assert sl.members(sl.N500, date(2027, 4, 2)) == ({"TCS"}, "")
    assert "applied backwards" in sl.members(sl.N500, date(2025, 6, 16))[1]
    got, note = sl.members(sl.N500, date(2027, 3, 31))
    assert got == {"ETERNAL"} and "the newest saved" in note
    monkeypatch.setattr(iw, "snapshots", lambda c: [])
    assert sl.members(sl.N500, date(2027, 4, 2))[0] is None


def test_all_is_no_filter():
    assert sl.members("All", date(2026, 12, 23)) == (None, "") == sl.members(None, date(2026, 12, 23))


def test_the_nightly_update_saves_the_list():
    assert "N500" in iw.refresh.__defaults__[0]
