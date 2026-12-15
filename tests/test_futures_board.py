"""Futures board and the settle_price guard: one test per trap that broke the old page."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import futures_board as fb

D = [pd.Timestamp(x) for x in ("2026-11-20", "2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27")]
NOV, DEC, JAN = (pd.Timestamp(x) for x in ("2026-11-23", "2026-12-29", "2027-01-25"))


def row(d, e, oi, px, vol=1000, chg=0):
    return dict(trade_date=d, expiry_date=e, close_price=px, contracts=vol, value_lacs=1.0,
                open_interest=oi, chg_in_oi=chg)


def spot(days, vals):
    s = pd.Series(vals, index=days, dtype=float)
    return pd.DataFrame({"open": s, "high": s, "low": s, "close": s, "prev": s.shift()})


@pytest.mark.parametrize("d_px,d_oi,state", [
    (5, 100, "Long build-up"), (-5, 100, "Short build-up"), (5, -100, "Short covering"),
    (-5, -100, "Long unwinding"), (5, 4, "Quiet"), (5, 9, "Quiet"), (0.1, 100, "Unclear"),
    (np.nan, 100, "Unclear"), (5, np.nan, "Unclear")])
def test_states(d_px, d_oi, state):
    assert fb.state_of(d_px, d_oi, 1000.0, 1000.0) == state


def test_emptied_month_is_an_exit_and_tiny_months_are_quiet():
    assert fb.state_of(5, -500, 1000.0, 0.0) == "Short covering"
    assert fb.state_of(5, 3, 1000.0, 12.0) == "Quiet"
    assert fb.state_of(5, 0, 1000.0, 0.0) == "Unclear"


def test_roll_is_not_a_build_and_a_dead_contract_fakes_nothing():
    m = fb.prepare_months(pd.DataFrame([
        row(D[0], NOV, 650_000, 100.0), row(D[0], DEC, 650_000, 101.0),
        row(D[1], NOV, 325_000, 102.0), row(D[1], DEC, 975_000, 103.0),
        row(D[2], DEC, 975_000, 104.0)]), 65, D[:3])
    h = fb.totals(m, spot(D[:3], [100, 102, 103]))
    assert h["d_oi"].tolist()[1:] == [0.0, 0.0] and h["state"].tolist()[1:] == ["Quiet", "Quiet"]
    t = fb.months_today(m, D[1], 102.0, lambda d, e: 0 if e == NOV else 24)
    assert t["state"].tolist() == ["Roll", "Roll"] and t["lean"].tolist() == [0, 0]
    far = fb.months_today(m, D[1], 102.0, lambda d, e: 9)
    assert "Roll" not in far["state"].tolist()


def test_price_never_switches_contract():
    """Expiry day: price and its change are the surviving month's own."""
    m = fb.prepare_months(pd.DataFrame([row(D[0], NOV, 65, 100.0), row(D[0], DEC, 65, 150.0),
                                        row(D[1], NOV, 65, 90.0), row(D[1], DEC, 65, 140.0)]), 65, D[:2])
    n = fb.totals(m, spot(D[:2], [100, 90])).iloc[-1]
    assert (n["expiry"], n["px"], n["d_px"]) == (DEC, 140.0, -10.0)


def test_untraded_month_has_no_price_no_change_no_carry():
    m = fb.prepare_months(pd.DataFrame([row(D[0], DEC, 650, 100.0), row(D[0], JAN, 650, 500.0, vol=0),
                                        row(D[1], DEC, 650, 101.0), row(D[1], JAN, 650, 500.0, vol=0)]), 65, D[:2])
    n = fb.totals(m, spot(D[:2], [100, 101])).iloc[-1]
    assert np.isnan(n["carry"]) and m["px"].isna().sum() == 2


def test_carry_is_between_months_of_the_same_moment():
    m = fb.prepare_months(pd.DataFrame([row(D[4], DEC, 650, 25699.3), row(D[4], JAN, 650, 25853.3)]), 65, D)
    n = fb.totals(m, spot([D[4]], [25607.2])).iloc[-1]
    assert n["carry"] == pytest.approx((25853.3 / 25699.3 - 1) * 36500 / 27) and n["carry_pts"] == pytest.approx(154)


def test_gap_in_the_store_uses_the_files_change_and_no_price_change():
    m = fb.prepare_months(pd.DataFrame([row(D[0], DEC, 650, 100.0), row(D[2], DEC, 6500, 120.0, chg=130)]), 65, D[:3])
    r = m.iloc[-1]
    assert r["d_oi"] == 2 and np.isnan(r["d_px"])


def test_new_month_counts_as_new_and_the_first_session_as_unknown():
    m = fb.prepare_months(pd.DataFrame([row(D[0], DEC, 650, 1.0, chg=650), row(D[1], DEC, 650, 1.0),
                                        row(D[1], JAN, 130, 1.0, chg=130)]), 65, D[:2])
    assert np.isnan(m[m["trade_date"] == D[0]]["d_oi"].iloc[0])
    assert m[(m["trade_date"] == D[1]) & (m["expiry"] == JAN)]["d_oi"].iloc[0] == 2


def test_wrong_price_series_gives_no_basis():
    m = fb.prepare_months(pd.DataFrame([row(D[0], DEC, 650, 100.0)]), 65, D[:1])
    n = fb.totals(m, spot([D[0]], [500.0])).iloc[-1]
    assert np.isnan(n["basis"]) and not n["spot_ok"]
    assert fb.totals(m, spot([], [])).iloc[-1]["spot_ok"]               # no close at all: not a mismatch


def test_rank_ignores_expiry_days():
    h = pd.DataFrame({"d_oi_pct": [1.0] * 40 + [2.0], "is_expiry": [False] * 41})
    assert fb.oi_rank(h) == 1.0
    h.loc[40, "is_expiry"] = True
    assert np.isnan(fb.oi_rank(h))
    assert np.isnan(fb.oi_rank(h.head(10)))


def test_cycle_sums_changes_so_expired_contracts_do_not_matter():
    h = pd.DataFrame({"trade_date": D[2:], "oi": [1100.0, 900.0, 950.0], "d_oi": [100.0, 50.0, 50.0],
                      "prev": [100.0, 101.0, 102.0], "spot": [101.0, 102.0, 110.0]})
    c = fb.cycle_read(h, D[2])
    assert c["oi_pct"] == pytest.approx(20) and c["px_pct"] == pytest.approx(10) and c["state"] == "Long build-up"
    assert fb.cycle_read(h, None) == {}


def test_roll_curve_uses_finished_expiries_only():
    rows = []
    days = pd.bdate_range("2026-09-01", "2026-11-27")
    for e, nx in ((pd.Timestamp("2026-09-29"), pd.Timestamp("2026-10-27")), (pd.Timestamp("2026-10-27"), pd.Timestamp("2026-11-23"))):
        lo = pd.Timestamp("2026-09-01") if e.month == 9 else pd.Timestamp("2026-09-30")
        for d in days[(days >= lo) & (days <= e)]:
            rows += [row(d, e, 650, 1.0), row(d, nx, 650, 1.0)]
    m = fb.prepare_months(pd.DataFrame(rows).drop_duplicates(["trade_date", "expiry_date"]), 65)
    q = fb.roll_curve(m, pd.Timestamp("2026-10-26"))
    assert q["n"].max() == 1 and q["mid"].iloc[0] == pytest.approx(0.5)
    assert fb.roll_curve(m, pd.Timestamp("2026-09-02")).empty


# ── database ────────────────────────────────────────────────────────────────────────────
def frow(d, sym, inst, e, px, settle, oi=65_000, vol=500, chg=0, k=0.0, ot="XX"):
    return dict(trade_date=d, instrument=inst, symbol=sym, expiry_date=e, strike_price=k, option_type=ot,
                open_price=px, high_price=px, low_price=px, close_price=px, settle_price=settle, contracts=vol,
                value_lacs=vol * 65 * px / 1e5, open_interest=oi, chg_in_oi=chg)


@pytest.fixture
def fut_db(temp_db):
    from src.data.repository import upsert_fno_bhavcopy, upsert_index_data
    days = [x.date() for x in D[2:]]
    for n, (d, u) in enumerate(zip(days, (25819.25, 25884.5, 25607.2))):
        upsert_index_data(pd.DataFrame([dict(
            trade_date=d, index_name="Nifty 50", open_val=u, high_val=u, low_val=u, close_val=u, prev_close=u - 1,
            points_chg=1.0, pct_chg=0.0, volume=0, turnover_cr=0.0, pe_ratio=0.0, pb_ratio=0.0, div_yield=0.0)]))
        upsert_fno_bhavcopy(pd.DataFrame(
            [frow(d, "NIFTY", "FUTIDX", e.date(), u + a, 1.0, 65_000 * (n + 1), chg=65_000) for e, a in ((DEC, 90.0), (JAN, 240.0))]))
    return days


def test_board_end_to_end(fut_db):
    b = fb.get_futures_board(fut_db[-1], "NIFTY")
    n = b["hist"].iloc[-1]
    assert b["lot"] == 65 and n["px"] == pytest.approx(25697.2) and n["d_oi"] == 2000
    assert n["state"] == "Short build-up" and b["today"]["share"].tolist() == [0.5, 0.5]
    assert fb.get_futures_board(fut_db[-1], "NOPE") == {}


def test_board_is_point_in_time(fut_db):
    assert fb.get_futures_board(fut_db[1], "NIFTY")["hist"]["trade_date"].max() == D[3]


def test_rollover_uses_todays_close_and_keeps_holiday_moved_months(fut_db):
    from src.analytics.fno_activity import get_index_futures_rollover
    r = get_index_futures_rollover(fut_db[-1], "NIFTY")
    assert r["settle_price"].tolist() == pytest.approx([25697.2, 25847.2])
    assert r["expiry_rank"].tolist() == ["Near Month", "Mid Month"]


def _session(d, settle_of, n=30):
    return pd.DataFrame([frow(d, f"S{i}", "FUTSTK", DEC.date(), 100.0 + i, settle_of(100.0 + i)) for i in range(n)])


def test_same_day_settlement_is_rewritten_at_write_time(temp_db):
    from src.data.repository import query_dataframe, upsert_fno_bhavcopy
    upsert_fno_bhavcopy(_session(D[2].date(), lambda p: p - 3))
    second = _session(D[3].date(), lambda p: p)                       # the DAT fallback
    second["close_price"] += 5
    second["settle_price"] = second["close_price"]
    second = pd.concat([second, pd.DataFrame([frow(D[3].date(), "NEW", "FUTSTK", DEC.date(), 7.0, 7.0)])])
    upsert_fno_bhavcopy(second)
    q = query_dataframe("SELECT symbol, close_price c, settle_price s FROM fno_bhavcopy WHERE trade_date = ?", [D[3].date()])
    old = q[q["symbol"] != "NEW"]
    assert (old["c"] - old["s"] == 5).all() and q.loc[q["symbol"] == "NEW", "s"].isna().all()


def test_a_correct_file_is_left_alone(temp_db):
    from src.data.repository import query_dataframe, upsert_fno_bhavcopy
    upsert_fno_bhavcopy(_session(D[2].date(), lambda p: p - 3))
    upsert_fno_bhavcopy(_session(D[3].date(), lambda p: p - 1))
    q = query_dataframe("SELECT close_price - settle_price d FROM fno_bhavcopy WHERE trade_date = ?", [D[3].date()])
    assert (q["d"] == 1).all()


def test_guard_without_history_keeps_the_file(temp_db):
    from src.data.repository import query_dataframe, upsert_fno_bhavcopy
    upsert_fno_bhavcopy(_session(D[2].date(), lambda p: p))
    assert query_dataframe("SELECT COUNT(*) n FROM fno_bhavcopy WHERE settle_price IS NULL")["n"].iloc[0] == 0


def test_composite_score_price_and_oi(temp_db):
    """Price from yesterday's own close, OI from all months: a pure roll is not unwinding."""
    from src.analytics.fno_signals import get_fno_composite_signals
    from src.data.repository import upsert_daily_data, upsert_fno_bhavcopy
    for d, near, nxt, px in ((D[2], 900_000, 100_000, 100.0), (D[3], 400_000, 600_000, 103.0)):
        upsert_fno_bhavcopy(pd.DataFrame([frow(d.date(), "AAA", "FUTSTK", DEC.date(), px, px, near),
                                          frow(d.date(), "AAA", "FUTSTK", JAN.date(), px + 1, px + 1, nxt)]))
    upsert_daily_data(pd.DataFrame([dict(
        trade_date=D[3].date(), symbol="AAA", series=s, prev_close=100.0, open_price=100.0, high_price=103.0, low_price=99.0,
        last_price=103.0, close_price=103.0, avg_price=102.0, ttl_trd_qnty=1, turnover_lacs=1.0, no_of_trades=1,
        deliv_qty=1, deliv_per=1.0) for s in ("EQ", "BL")]))
    r = get_fno_composite_signals(D[3].date())
    assert len(r) == 1                                                # two series, one stock
    assert r["price_chg_pct"].iloc[0] == 3.0 and r["oi_chg_pct"].iloc[0] == 0.0
    assert r["oi_matrix_signal"].iloc[0] == "Bullish"


def test_index_settlement_session_has_no_word_but_a_stock_keeps_it():
    m = fb.prepare_months(pd.DataFrame([row(D[0], NOV, 65_000, 100.0), row(D[0], DEC, 65_000, 101.0),
                                        row(D[1], NOV, 65_000, 90.0), row(D[1], DEC, 130_000, 91.0)]), 65, D[:2])
    sp = spot(D[:2], [100, 90])
    assert fb.session_states(m, sp, "FUTIDX")["state"].tolist()[-1] == "Roll"
    assert fb.session_states(m, sp, "FUTSTK")["state"].tolist()[-1] == "Short build-up"
    assert fb.session_states(m.iloc[:0], sp, "FUTIDX").empty


def test_cycle_word_is_judged_against_usual_growth():
    h = pd.DataFrame({"trade_date": D[2:], "oi": [1020.0, 1040.0, 1060.0], "d_oi": [20.0] * 3, "prev": [100.0] * 3,
                      "spot": [101.0, 102.0, 103.0], "is_expiry": False, "state": "Long build-up"})
    assert fb.cycle_read(h, D[2])["state"] == "Long build-up"
    assert fb.cycle_read(h, D[2], 6.0)["state"] == "Quiet"
    assert fb.cycle_read(h, D[2], 12.0)["state"] == "Short covering"
    h.loc[2, ["is_expiry", "state"]] = [True, "Roll"]
    assert fb.cycle_read(h, D[2])["sessions"] == 2


def test_split_day_price_is_unknown_not_a_crash(temp_db):
    from src.analytics.fno_signals import get_fno_composite_signals
    from src.data.repository import upsert_daily_data, upsert_fno_bhavcopy
    for d, px in ((D[2], 2000.0), (D[3], 1000.0)):
        upsert_fno_bhavcopy(pd.DataFrame([frow(d.date(), "AAA", "FUTSTK", DEC.date(), px, px, 900_000)]))
    upsert_daily_data(pd.DataFrame([dict(
        trade_date=D[3].date(), symbol="AAA", series="EQ", prev_close=2000.0, open_price=1000.0, high_price=1000.0, low_price=1000.0,
        last_price=1000.0, close_price=1000.0, avg_price=1000.0, ttl_trd_qnty=1, turnover_lacs=1.0, no_of_trades=1, deliv_qty=1, deliv_per=1.0)]))
    r = get_fno_composite_signals(D[3].date())
    assert np.isnan(r["price_chg_pct"].iloc[0]) and r["oi_matrix_signal"].iloc[0] == "Neutral"
    scan = fb.get_stock_futures_scan(D[3].date())
    assert scan["state"].iloc[0] == "Unclear" and np.isnan(scan["Day %"].iloc[0]) and "bonus" in scan["Note"].iloc[0]


# ── price action candles ────────────────────────────────────────────────────────────────
def ohlc(d, e, oi, o, h, l, c, vol=1000, chg=0):
    return {**row(d, e, oi, c, vol, chg), "open_price": o, "high_price": h, "low_price": l}


def test_session_ohlc_keeps_only_a_real_candle():
    m = fb.prepare_months(pd.DataFrame([
        ohlc(D[0], DEC, 650, 100, 105, 98, 101),        # real
        ohlc(D[1], DEC, 650, 0, 0, 0, 102),             # old-format zeros
        ohlc(D[2], DEC, 650, 100, 101, 99, 103),        # high under the close: broken
        ohlc(D[3], DEC, 650, 100, 105, 98, 101, vol=0),  # did not trade: stale close
    ]), 65, D[:4]).sort_values("trade_date")
    assert m["ohlc_ok"].tolist() == [True, False, False, False]
    assert m["high"].iloc[0] == 105 and m[["open", "high", "low"]].iloc[1:].isna().all().all()


def test_prepare_months_without_ohlc_columns_still_works():
    m = fb.prepare_months(pd.DataFrame([row(D[0], DEC, 650, 100.0)]), 65, D[:1])
    assert not m["ohlc_ok"].any() and m["open"].isna().all()


def test_contract_path_follows_one_contract_with_the_grids_word():
    raw = pd.DataFrame([ohlc(D[0], DEC, 6500, 100, 101, 99, 100), ohlc(D[1], DEC, 7150, 100, 103, 99, 102),
                        ohlc(D[2], DEC, 6500, 102, 102, 97, 98), ohlc(D[1], JAN, 650, 101, 104, 100, 103, chg=650)])
    m = fb.prepare_months(raw, 65, D[:3])
    g = fb.contract_path(m, D[:3], DEC)
    assert g["expiry"].eq(DEC).all() and len(g) == 3                  # JAN never stitched in
    assert g["oi0"].tolist()[1:] == [100.0, 110.0] and g["up"].tolist()[1:] == [True, False]
    assert g["state"].tolist()[1:] == ["Long build-up", "Long unwinding"]
    assert np.isnan(g["d_oi"].iloc[0])                                # window's first session: a level only
    j = fb.contract_path(m, D[:3], JAN)
    assert len(j) == 1 and j["oi0"].iloc[0] == 0.0                     # listed that day: all of it new
    assert fb.contract_path(m, D[:3], pd.Timestamp("2027-02-23")).empty


def test_all_months_path_is_roll_free_and_settlement_is_a_step_not_unwinding():
    # D0: NOV 100 + DEC 50 lots · D1 (NOV expiry): 20 roll out of NOV into DEC, NOV 80 settles at the bell
    # · D2: NOV gone, DEC +10 (a real build)
    raw = pd.DataFrame([ohlc(D[0], D[1], 6500, 100, 101, 99, 100), ohlc(D[0], DEC, 3250, 100, 101, 99, 101),
                        ohlc(D[1], D[1], 5200, 100, 101, 99, 100), ohlc(D[1], DEC, 4550, 100, 102, 99, 102),
                        ohlc(D[2], DEC, 5200, 102, 104, 101, 103)])
    m = fb.prepare_months(raw, 65, D[:3])
    hist = fb.session_states(m, spot(D[:3], [100.0, 100.0, 101.0]), "FUTIDX")
    g = fb.all_months_path(m, hist, D[1:3])
    assert g["level"].tolist() == [0.0, -70.0]          # base = 150 lots the close before the window
    assert g["d_oi"].tolist() == [0.0, 10.0]           # the roll nets to nothing; D2's own build is +10
    assert g["gap"].iloc[1] == -80.0                    # NOV's 80 left at settlement: a step, not D2's word
    assert g["state"].iloc[1] == "Long build-up"
    assert g["switch"].tolist() == [False, False]       # both sessions priced off DEC (NOV expires on D1)


def test_cycle_as_of_starts_after_the_expiry_and_uses_that_cycles_own_usual():
    days = [pd.Timestamp(x) for x in ("2026-11-19", "2026-11-20", "2026-11-23", "2026-11-25", "2026-11-26")]
    hist = pd.DataFrame({"trade_date": days, "is_expiry": [True, False, False, True, False],
                         "spot": [100.0, 101.0, 102.0, 103.0, 104.0], "prev": [99.0, 100.0, 101.0, 102.0, 103.0],
                         "oi": [1000.0, 1010.0, 1020.0, 1100.0, 1110.0], "d_oi": [5.0, 10.0, 10.0, 80.0, 10.0],
                         "state": ["Roll", "Long build-up", "Long build-up", "Roll", "Long build-up"]})
    usual = {days[1]: {1: 1.0, 2: 1.0}, days[4]: {1: 50.0}}
    c = fb.cycle_as_of(hist, days[2], usual)                 # cycle from 20 Nov, 2 sessions
    assert c["start"] == days[1] and c["sessions"] == 2 and c["usual"] == 1.0
    e = fb.cycle_as_of(hist, days[3], usual)                 # expiry day: left out, still 2 sessions
    assert e["sessions"] == 2 and e["usual"] == 1.0
    n = fb.cycle_as_of(hist, days[4], usual)                 # next cycle judged by ITS own usual table
    assert n["start"] == days[4] and n["usual"] == 50.0
    assert fb.cycle_as_of(hist, days[0], usual) == {}        # no expiry before it in the history


def test_usual_table_matches_usual_growth():
    rows = []
    days = list(pd.bdate_range("2026-01-01", periods=140))
    exps = [days[i] for i in range(19, 140, 20)]
    for d in days:
        for e in exps:
            if e >= d and (e - d).days < 70:
                rows.append(row(d, e, 6500 + 65 * ((d.dayofyear * 7 + e.month) % 13), 100.0))
    every = fb.prepare_months(pd.DataFrame(rows), 65, days)
    starts = [days[e_i + 1] for e_i in (99, 119)]
    fast = fb.usual_table(every, starts, kmax=12)
    for s0 in starts:
        for k in range(1, 13):
            a, b = fast[s0][k], fb.usual_growth(every, s0, k)
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b)


# ── the hover's contract life (Index F&O futures tooltip, one session = one candle) ─────────────
def _every():
    days = pd.bdate_range("2026-09-01", "2026-12-11")
    rows = []
    for e, first in ((pd.Timestamp("2026-11-23"), days[0]), (pd.Timestamp("2026-12-29"), pd.Timestamp("2026-09-30"))):
        k = 0
        for d in days:
            if first <= d <= e:
                k += 1
                rows.append(dict(trade_date=d, expiry=e, oi=100.0 * k))
    return pd.DataFrame(rows), pd.Series(np.linspace(100, 200, len(days)), index=days)


def test_life_word_reads_oi_and_price():
    assert fb.life_word(50, 1000, 5, 100) == "long build-up"
    assert fb.life_word(50, 1000, -5, 100) == "short build-up"
    assert fb.life_word(-50, 1000, 5, 100) == "short covering"
    assert fb.life_word(-50, 1000, -5, 100) == "long unwinding"
    assert fb.life_word(5, 1000, 5, 100) == "OI flat"                 # under 1% of the OI
    assert fb.life_word(50, 1000, 0.1, 100).endswith("price flat")    # under 0.3%
    assert fb.life_word(50, 1000, 5, None) == ""


def test_contract_life_listing_previous_contract_and_window():
    every, spot = _every()
    life = fb.contract_life(every, spot, "2026-12-29", lot_ratio=0.5)
    assert life["listed"] and life["dates"][0] == pd.Timestamp("2026-09-30")
    assert life["oi"][0] == 50.0                                       # own lot
    assert life["prev_e"] == pd.Timestamp("2026-11-23")
    assert fb.window_start(life) == pd.Timestamp("2026-10-23")
    r = fb.contract_runs(life, "2026-12-11")
    assert "open before" in r["lst"] and r["opens"] is None
    tot = sum(float(t.split("OI ")[1].split(" ")[0].replace(",", "").replace("−", "-")) for _, t in r["runs"])
    i0 = next(i for i, d in enumerate(life["dates"]) if d >= pd.Timestamp("2026-10-23"))
    assert tot == life["oi"][-1] - life["oi"][i0 - 1]                  # the runs add up, back to back
    assert any("roll (23 Nov expiry)" in t for _, t in r["runs"])


def test_first_contract_in_archive_is_not_called_listed():
    every, spot = _every()
    life = fb.contract_life(every, spot, "2026-11-23")
    assert not life["listed"] and "archive" in fb.contract_runs(life, "2026-11-20")["lst"]


def test_window_not_open_yet():
    every, spot = _every()
    life = fb.contract_life(every, spot, "2026-12-29")
    life = {**life, "prev_e": pd.Timestamp("2026-12-25")}              # its window opens 25 Nov
    assert fb.contract_runs(life, "2026-11-02")["opens"] == pd.Timestamp("2026-11-25")


def test_life_runs_under_three_sessions():
    d = list(pd.bdate_range("2026-12-01", periods=2))
    r = fb.life_runs(d, [10.0, 20.0], [100.0, 101.0], 0, 1, 0.0, 99.0)
    assert r[2] == ("", "—") and r[0][1].startswith("1 session · OI +10")
