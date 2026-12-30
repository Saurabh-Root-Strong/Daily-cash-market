"""Sector Rotation's futures / options columns: one test per fault found in the Dec-2026 audit."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import fno_stocks as fs

NOV, DEC, JAN = date(2026, 11, 23), date(2026, 12, 29), date(2027, 1, 25)
D0, D1 = date(2026, 11, 26), date(2026, 11, 27)          # 21+ sessions from expiry
SYMS = [f"S{i:02d}" for i in range(30)]


@pytest.fixture
def db(temp_db):
    from src.analytics import options_board as ob
    from src.data.repository import upsert_index_data
    days = [d.date() for d in pd.bdate_range("2026-11-02", "2026-12-29") if d.date() != date(2026, 11, 24)]
    upsert_index_data(pd.DataFrame([dict(trade_date=d, index_name="Nifty 50", open_val=1, high_val=1, low_val=1, close_val=1,
                                         prev_close=1, points_chg=0, pct_chg=0, volume=1, turnover_cr=1, pe_ratio=1,
                                         pb_ratio=1, div_yield=1) for d in days]))
    ob._CAL.clear()
    fs._nse_holidays.cache_clear()
    yield
    ob._CAL.clear()


def store(rows):
    from src.data.repository import upsert_fno_bhavcopy
    out = []
    for d, sym, exp, px, oi, *rest in rows:
        vol, inst, k, o = (list(rest) + [500, "FUTSTK", 0.0, "XX"][len(rest):])
        out.append(dict(trade_date=d, instrument=inst, symbol=sym, expiry_date=exp, strike_price=float(k), option_type=o,
                        open_price=px, high_price=px, low_price=px, close_price=px, settle_price=px,   # settle = same day
                        contracts=vol, value_lacs=1.0, open_interest=oi, chg_in_oi=0))
    upsert_fno_bhavcopy(pd.DataFrame(out))


def pos(d=D1):
    return fs.get_fno_positioning_by_symbol(d).set_index("symbol")


def two_days(near0=1000, near1=1100, next0=500, next1=500, px0=100.0, px1=102.0, sym="S00", days=(D0, D1), vol0=500):
    a, b = days
    return [(a, sym, DEC, px0, near0, vol0), (a, sym, JAN, px0, next0, vol0), (b, sym, DEC, px1, near1), (b, sym, JAN, px1, next1)]


def test_price_change_comes_from_stored_closes_not_settle(db):
    store(two_days())                                     # settle == today's close: the old code read 0%
    r = pos().loc["S00"]
    assert r["near_price_chg_pct"] == 2.0 and r["near_signal"] == "Long Buildup"


def test_untraded_contract_has_no_price_change(db):
    store(two_days(vol0=0))
    r = pos().loc["S00"]
    assert np.isnan(r["near_price_chg_pct"]) and r["near_signal"] == "Neutral" and r["all_signal"] == "OI N/A"


def test_roll_between_months_is_not_a_view_for_all_months(db):
    store(two_days(near0=10_000, near1=6_000, next0=1_000, next1=5_010))
    r = pos().loc["S00"]
    assert r["near_oi_chg_pct"] == -40.0 and r["all_signal"] == "Neutral"


def test_single_months_say_nothing_in_the_last_sessions(db):
    store(two_days(days=(date(2026, 12, 22), date(2026, 12, 23))))
    r = pos(date(2026, 12, 23)).loc["S00"]
    assert r["rolling"] and r["near_signal"] == r["next_signal"] == "Rolling" and r["all_signal"] == "Long Buildup"


def test_first_sessions_after_the_roll_are_shown(db):
    """They are clean (48% build vs 40% normally); the old code blanked exactly these."""
    fri = date(2026, 11, 20)
    store([(fri, "S00", NOV, 100.0, 1), (NOV, "S00", NOV, 100.0, 1), (date(2026, 11, 25), "S00", DEC, 100.0, 1)]
          + two_days())
    r = pos().loc["S00"]
    assert r["days_since_roll"] >= 0 and not r["rolling"] and r["near_signal"] == "Long Buildup"


def test_expired_contract_is_in_neither_side(db):
    store([(NOV, "S00", NOV, 100.0, 9_000), (NOV, "S00", DEC, 100.0, 1_000), (date(2026, 11, 25), "S00", DEC, 102.0, 1_100)])
    r = pos(date(2026, 11, 25)).loc["S00"]
    assert r["all_oi_chg_pct"] == 10.0 and r["all_signal"] == "Long Buildup"


def test_expiry_day_price_is_the_surviving_month(db):
    a, b = date(2026, 12, 28), DEC
    store([(a, "S00", DEC, 100.0, 1000), (a, "S00", JAN, 100.0, 1000), (b, "S00", DEC, 90.0, 100), (b, "S00", JAN, 103.0, 2000)])
    r = pos(b).loc["S00"]
    assert r["all_price_chg_pct"] == 3.0 and r["all_signal"] == "Long Buildup" and r["all_oi_chg_pct"] == 5.0


def test_after_the_expiry_close_near_is_the_surviving_month(db):
    from src.analytics.fno_expiry import get_stock_monthly_expiries
    a, b, feb = date(2026, 12, 28), DEC, date(2027, 2, 23)
    store([(d, "S00", e, 100.0, oi) for d, k in ((a, 0), (b, 1)) for e, oi in ((DEC, (1000, 100)[k]), (JAN, (1000, 2000)[k]), (feb, 300))])
    r = pos(b).loc["S00"]
    assert (r["near_oi"], r["next_oi"], r["far_oi"], r["fut_oi_total"]) == (2000, 300, 0, 2400) and r["rolling"]
    assert get_stock_monthly_expiries(a) == [DEC, JAN, feb] and get_stock_monthly_expiries(b) == [JAN, feb]


def test_split_is_not_a_build(db):
    from src.data.repository import get_repository
    store(two_days(near1=2000, next1=1000, px1=50.0))
    assert pos().loc["S00", "all_signal"] == "Short Buildup"
    with get_repository()._cm.connect() as c:
        cols = [x[1] for x in c.execute("PRAGMA table_info('corp_actions')").fetchall()]
        row = {"symbol": "S00", "ex_date": D1, "kind": "BONUS", "share_factor": 2.0, "subject": "BONUS 1:1"}
        use = [k for k in row if k in cols]
        c.execute(f"INSERT INTO corp_actions ({', '.join(use)}) VALUES ({', '.join('?' * len(use))})", [row[k] for k in use])
    r = pos().loc["S00"]
    assert r["all_signal"] == r["near_signal"] == r["next_signal"] == "Units changed" and np.isnan(r["near_oi_chg_pct"])
    b = fs.get_fno_expiry_breakdown_by_symbol(D1).set_index("symbol").loc["S00"]
    assert b["near_fut_label"].startswith("✂") and b["all_fut_label"].startswith("✂")


def test_next_month_fill_up_needs_more_than_the_peers(db):
    rows = []
    for i, s in enumerate(SYMS):
        rows += two_days(next0=1000, next1=1060 + i, sym=s)          # all rise 6-9%, price up
    rows += two_days(next0=1000, next1=1500, sym="BIG") + two_days(next0=1000, next1=900, sym="OUT")
    store(rows)
    r = pos()
    assert r.loc["BIG", "next_signal"] == "Long Buildup" and r.loc["OUT", "next_signal"] == "Short Covering"
    assert r.loc["S05", "next_signal"] == "Neutral" and r.loc["S05", "next_oi_chg_pct"] > 0.5


def test_below_median_growth_is_not_called_an_exit():
    assert fs._fill_up_signal(1.0, 2.0, -3.0) == "Neutral" and fs._fill_up_signal(1.0, -2.0, 3.0) == "Neutral"
    assert fs._fill_up_signal(1.0, 2.0, np.nan) == "Neutral"


def test_few_peers_means_no_ranking():
    assert fs._peer_z(pd.Series([1.0, 2.0, 50.0])).isna().all()
    assert fs._peer_z(pd.Series([1.0] * 40)).isna().all()


def test_hole_in_the_store_compares_nothing(db):
    store(two_days(days=(date(2026, 11, 25), D1)))        # 26 Nov held, not stored
    r = pos().loc["S00"]
    assert np.isnan(r["near_oi_chg_pct"]) and r["near_signal"] == "OI N/A" and r["all_signal"] == "OI N/A"
    assert fs.get_fno_expiry_breakdown_by_symbol(D1)["near_fut_label"].tolist() == ["—"]


def test_empty_and_first_ever_session(db):
    assert fs.get_fno_positioning_by_symbol(D1).empty and fs.get_fno_expiry_breakdown_by_symbol(D1).empty
    assert fs.get_sector_fno_aggregate(D1).empty
    store([(D1, "S00", DEC, 100.0, 1000)])
    assert pos().loc["S00", "near_signal"] == "OI N/A"


def test_session_not_ingested_yet_is_empty_not_yesterday(db):
    store(two_days())
    assert fs.get_fno_positioning_by_symbol(date(2026, 11, 30)).empty


def test_future_rows_do_not_leak(db):
    store(two_days())
    a = fs.get_fno_expiry_breakdown_by_symbol(D1)
    store([(date(2026, 11, 30), "S00", DEC, 500.0, 1_500), (date(2026, 11, 30), "S00", JAN, 500.0, 700)])
    pd.testing.assert_frame_equal(a, fs.get_fno_expiry_breakdown_by_symbol(D1))


def test_far_month_has_no_colour_and_needs_volume(db):
    FEB = date(2027, 2, 23)
    store(two_days() + [(D0, "S00", FEB, 100.0, 100), (D1, "S00", FEB, 101.0, 140, 150)]
          + two_days(sym="S01") + [(D0, "S01", FEB, 100.0, 100), (D1, "S01", FEB, 101.0, 140, 30)])
    b = fs.get_fno_expiry_breakdown_by_symbol(D1).set_index("symbol")["far_fut_label"]
    assert b["S00"] == "OI +40%" and b["S01"] == "—"


def test_option_strike_untraded_yesterday_gives_no_premium_change(db):
    def opts(v0):
        return [(D0, "S00", DEC, 5.0, 100, v0, "OPTSTK", 100, o) for o in ("CE", "PE")] + \
               [(D1, "S00", DEC, 9.0, 150, 80, "OPTSTK", 100, o) for o in ("CE", "PE")]
    store(two_days() + opts(0))
    assert fs.get_fno_expiry_breakdown_by_symbol(D1)["near_call_sig"].tolist() == ["—"]
    store(two_days() + opts(50))
    assert fs.get_fno_expiry_breakdown_by_symbol(D1)["near_call_sig"].tolist() == ["C.Buying"]


@pytest.mark.parametrize("c", ["Buying", "Writing", "SC", "LE", "Neutral"])
@pytest.mark.parametrize("p", ["Buying", "Writing", "SC", "LE", "Neutral"])
def test_label_colour_is_never_against_a_leg(c, p):
    cs, ps = f"C.{c}", f"P.{p}"
    lab, a, b = fs._combined_opt_label(cs, ps, 1.0), fs._opt_sentiment(cs), fs._opt_sentiment(ps)
    if lab[0] in "🔥🟢":
        assert min(a, b) >= 0 and max(a, b) == 1
    if lab[0] in "❄🔴":
        assert max(a, b) <= 0 and min(a, b) == -1
    if a * b < 0 and {c, p} not in ({"Buying"}, {"Writing"}):
        assert lab.startswith("⚪ Mixed")
    if lab[0] in "🔥❄":                                   # the legs on the label are the legs measured
        assert fs._LEG_SHORT[cs] in lab and fs._LEG_SHORT[ps] in lab


def test_unchanged_premium_is_neither_bought_nor_written():
    assert fs._opt_oi_prem_signal(5.0, 0.0, "CE") == "C.Neutral"


def test_settle_price_is_read_by_no_live_query():
    import inspect
    src = inspect.getsource(fs.get_fno_positioning_by_symbol) + inspect.getsource(fs.get_expiry_oi_trend)
    assert "settle_price" not in src
