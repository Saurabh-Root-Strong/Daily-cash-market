"""A day is re-loaded whole or not at all; a real crash is a move, a change of units is not."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import futures_stance as fs
from src.analytics import sector_stance as sst
from src.data.repository import get_repository, query_dataframe
from tests.test_fno_sanity_gate import _session

DAY = date(2026, 8, 26)


def test_a_failed_fno_load_leaves_the_stored_day(temp_db):
    repo = get_repository()
    repo.upsert_fno_bhavcopy(_session(DAY, 20_000_000))
    bad = _session(DAY, 20_000_000).drop(columns="value_lacs")            # fails in the INSERT, after the DELETE
    with pytest.raises(Exception):
        repo.upsert_fno_bhavcopy(bad)
    assert query_dataframe("SELECT COUNT(*) n FROM fno_bhavcopy", [])["n"].iloc[0] == 20
    assert repo.upsert_fno_bhavcopy(_session(DAY, 21_000_000)) == 20      # and the day can still be replaced
    assert query_dataframe("SELECT COUNT(*) n, SUM(open_interest) o FROM fno_bhavcopy", []).iloc[0].tolist() == [20, 21_000_000]


def _cash_day(prices: list, sym="X") -> pd.DataFrame:
    """prices: (open, close) per session, previous close printed raw as NSE does."""
    days = pd.bdate_range("2026-01-01", periods=len(prices)).date
    prev = [100.0] + [c for _, c in prices[:-1]]
    return pd.DataFrame(dict(trade_date=days, symbol=sym, series="EQ", prev_close=prev, open_price=[o for o, _ in prices],
                             high_price=0.0, low_price=0.0, last_price=0.0, close_price=[c for _, c in prices], avg_price=0.0,
                             ttl_trd_qnty=1, turnover_lacs=5000.0, no_of_trades=1, deliv_qty=1, deliv_per=50.0))


def test_cash_day_reloads_in_one_step(temp_db):
    repo, d = get_repository(), _cash_day([(100, 101)])
    repo.upsert_daily_data(d)
    repo.upsert_daily_data(d.assign(close_price=102.0))                   # same primary key, one transaction
    with pytest.raises(Exception):
        repo.upsert_daily_data(d.drop(columns="deliv_per"))
    assert query_dataframe("SELECT close_price c FROM daily_data", [])["c"].tolist() == [102.0]


def test_a_crash_is_kept_and_a_split_is_not(temp_db, monkeypatch):
    calm = [(100, 100)] * 8
    for sym, day in (("CRASH", (90, 64)), ("SPLIT", (50, 51)), ("NOOPEN", (0, 60))):
        d = _cash_day([*calm, day], sym)
        with get_repository()._cm.connect() as c:
            c.register("d", d)
            c.execute("INSERT INTO daily_data SELECT * FROM d")
    monkeypatch.setattr(sst, "_sector_map", lambda: dict.fromkeys(("CRASH", "SPLIT", "NOOPEN"), "IT"))
    monkeypatch.setattr(sst, "_sub_map", dict)
    last = sst.build_stocks(date(2026, 12, 31)).sort_values("trade_date").drop_duplicates("symbol", keep="last").set_index("symbol")["r"]
    assert np.isclose(last["CRASH"], -.36) and np.isnan(last["SPLIT"]) and np.isnan(last["NOOPEN"])
    c = fs._cash(date(2026, 1, 1), date(2026, 12, 31), {}).drop_duplicates("symbol", keep="last").set_index("symbol")["r"]
    assert np.isclose(c["CRASH"], -.36) and np.isnan(c["SPLIT"])


def test_a_futures_crash_needs_the_stocks_own_move():
    d = pd.Timestamp("2026-09-24")
    r = pd.DataFrame(dict(symbol=["A", "B", "C"], trade_date=d))
    cash = pd.DataFrame(dict(symbol=["A", "B"], trade_date=d, r=[-.36, -.31]))
    assert fs._confirmed(r, pd.Series([-.35, -.60, -.40]), cash).tolist() == [True, False, False]
    assert not fs._confirmed(r, pd.Series([-.35] * 3), None).any()


def test_merged_companies_take_a_peers_place_unless_the_master_knows_them(monkeypatch):
    monkeypatch.setattr(sst, "_merged", lambda: {"HDFC": "LICHSGFIN", "GONE": "UNKNOWN", "PEL": "BAJFINANCE"})
    m = {"LICHSGFIN": "Financial Services", "BAJFINANCE": "NBFC", "PEL": "Pharma"}
    assert sst._with_merged(m) == {**m, "HDFC": "Financial Services"}


def test_the_merged_companies_file_reads():
    assert set(sst._merged()) == {"HDFC", "IDFC", "MINDTREE", "PEL"}
