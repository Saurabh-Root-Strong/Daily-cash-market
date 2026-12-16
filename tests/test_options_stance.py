"""Options Analysis 'Expiry by expiry' table: which contracts are rows, and the stance rule."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import options_stance as os_


def _et(rows):
    return pd.DataFrame(rows, columns=["expiry", "kind", "left", "call_oi", "put_oi"])


def test_nifty_week_three_months_and_most_oi_beyond():
    et = _et([(date(2026, 12, 15), "weekly", 1, 50, 40),
              (date(2026, 12, 22), "weekly", 6, 20, 15),
              (date(2026, 12, 29), "monthly", 10, 30, 30),
              (date(2027, 1, 5), "weekly", 15, 2, 1),
              (date(2027, 1, 25), "monthly", 29, 5, 6),
              (date(2027, 2, 23), "monthly", 50, 1, 1),
              (date(2027, 3, 30), "monthly", 75, 9, 9)])
    assert os_.pick_rows(et) == [("week", date(2026, 12, 15)), ("near", date(2026, 12, 29)),
                                 ("next", date(2027, 1, 25)), ("far", date(2027, 2, 23)),
                                 ("big", date(2026, 12, 22))]


def test_expiring_today_is_not_a_row_and_month_end_week_has_no_week_row():
    et = _et([(date(2026, 12, 22), "weekly", 0, 90, 90),        # expires today: nothing left to trade
              (date(2026, 12, 29), "monthly", 4, 30, 30),       # nearest is the month-end itself
              (date(2027, 1, 25), "monthly", 23, 5, 6)])
    assert os_.pick_rows(et) == [("near", date(2026, 12, 29)), ("next", date(2027, 1, 25))]


def test_monthly_only_index_gets_quarterly_as_most_oi():
    et = _et([(date(2026, 12, 29), "monthly", 10, 30, 30), (date(2027, 1, 25), "monthly", 29, 5, 6),
              (date(2027, 2, 23), "monthly", 50, 1, 1), (date(2027, 3, 30), "monthly", 75, 2, 2),
              (date(2027, 6, 29), "monthly", 135, 1, 0)])
    assert os_.pick_rows(et)[-1] == ("big", date(2027, 3, 30))


def test_empty_or_all_expiring():
    assert os_.pick_rows(pd.DataFrame()) == []
    assert os_.pick_rows(_et([(date(2026, 12, 29), "monthly", 0, 1, 1)])) == []


@pytest.mark.parametrize("flow,active,lots,want", [
    (0.20, 0.05, 1e4, "bullish"), (-0.20, 0.05, 1e4, "bearish"), (0.10, 0.05, 1e4, "balanced"),
    (0.15, 0.05, 1e4, "bullish"), (0.9, 0.005, 1e4, "quiet"), (0.9, 0.05, 100, "quiet"),
    (np.nan, 0.05, 1e4, "no data")])
def test_stance_rule(flow, active, lots, want):
    assert os_.stance_of(flow, active, lots) == want


def test_realised_vol_ignores_the_future():
    idx = pd.bdate_range("2026-01-01", periods=60)
    c = pd.Series(np.r_[np.full(40, 100.0) * np.exp(np.cumsum(np.full(40, 0.01) * (-1) ** np.arange(40))),
                        np.full(20, 1e6)], index=idx)
    v = os_.realised_vol(c, idx[39])
    assert np.isfinite(v) and 10 < v < 30            # the 1e6 jump after the day never enters


def _has_data() -> bool:
    try:
        from src.data.repository import query_dataframe
        return bool(query_dataframe("SELECT count(*) n FROM fno_bhavcopy WHERE instrument='OPTIDX'", [])["n"].iat[0])
    except Exception:                                                  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
def test_table_row_matches_the_board_page():
    """The row's numbers are the board's own headline numbers for that contract."""
    from src.analytics import options_board as ob
    from src.data.repository import query_dataframe
    day = pd.Timestamp(query_dataframe("SELECT max(trade_date) d FROM fno_bhavcopy WHERE instrument='OPTIDX'",
                                       [])["d"].iat[0]).date()
    t = os_.index_table(day, "NIFTY")
    assert len(t) and set(t["slot"]) <= set(os_.SLOTS)
    r = t.iloc[0]
    b = ob.get_board(day, "NIFTY", r["expiry"], None)
    h = ob.headline(b, ob.apply_states(b["chain"]))
    assert np.isclose(r["pcr"], h["pcr"]) and np.isclose(r["max_pain"], h["max_pain"])
    assert np.isclose(r["lo"], h["lo"]) and np.isclose(r["hi"], h["hi"])
    assert (r["call_wall"] == (h["call_wall"] or {}).get("K")) and (r["put_wall"] == (h["put_wall"] or {}).get("K"))
