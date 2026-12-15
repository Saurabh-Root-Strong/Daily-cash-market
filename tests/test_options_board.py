"""Options board: every trap that gave the old page a wrong number has a test here."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.analytics import options_board as ob

D1, D2, D3 = pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-26"), pd.Timestamp("2026-11-27")


def row(day, k, side, oi, px, vol=1000, chg=0, value=0.0):
    return dict(trade_date=day, strike_price=float(k), option_type=side, close_price=px, high_price=px,
                low_price=px, contracts=vol, value_lacs=value, open_interest=oi, chg_in_oi=chg)


def chain(rows, lot=65, sessions=None):
    return ob.prepare_chain(pd.DataFrame(rows), lot, sessions)


# ── premium and OI change ───────────────────────────────────────────────────────────────
def test_change_is_against_the_previous_session_in_contracts():
    c = chain([row(D2, 25700, "CE", 6500, 300.0), row(D3, 25700, "CE", 13000, 100.0, chg=1)])
    r = c[c["trade_date"] == D3].iloc[0]
    assert (r["d_oi"], r["oi"], r["d_px"]) == (100, 200, -200)      # stored OI, not the file's change


def test_settle_price_is_never_read():
    import inspect
    src = inspect.getsource(ob)
    body = src.split('"""', 2)[2]
    assert "settle_price" not in body


@pytest.mark.parametrize("v1,v2", [(0, 10), (10, 0)])
def test_untraded_day_leaves_the_side_unknown(v1, v2):
    c = ob.apply_states(chain([row(D2, 100, "CE", 650, 5.0, v1), row(D3, 100, "CE", 6500, 9.0, v2)]))
    r = c[c["trade_date"] == D3].iloc[0]
    assert np.isnan(r["d_px"]) and r["state"] == "Unclear" and r["lean"] == 0


def test_missing_session_uses_the_files_change_and_no_premium():
    c = chain([row(D1, 100, "CE", 650, 5.0), row(D3, 100, "CE", 6500, 9.0, chg=1300)], 65, [D1, D2, D3])
    r = c[c["trade_date"] == D3].iloc[0]
    assert r["d_oi"] == 20 and np.isnan(r["d_px"])


def test_new_strike_is_flagged_not_named():
    c = ob.apply_states(chain([row(D2, 100, "CE", 650, 5.0), row(D3, 100, "CE", 650, 5.0),
                               row(D3, 200, "CE", 650, 9.0, chg=650)]))
    r = c[(c["K"] == 200)].iloc[0]
    assert r["is_new"] and r["state"] == "Unclear" and r["d_oi"] == 10


# ── states ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("side,doi,dx,state,lean", [
    ("CE", 50, 1, "Long build-up", 1), ("CE", 50, -1, "Short build-up", -1),
    ("CE", -50, 1, "Short covering", 1), ("CE", -50, -1, "Long unwinding", -1),
    ("PE", 50, 1, "Long build-up", -1), ("PE", 50, -1, "Short build-up", 1),
    ("PE", -50, 1, "Short covering", -1), ("PE", -50, -1, "Long unwinding", 1),
    ("CE", 1, 5, "Quiet", 0), ("CE", 50, 0, "Unclear", 0), ("CE", 50, np.nan, "Unclear", 0)])
def test_states(side, doi, dx, state, lean):
    assert ob.build_state(side, doi, dx, 100) == (state, lean)
    c = pd.DataFrame([dict(side=side, oi=100.0, d_oi=float(doi), d_px=float(dx))])
    v = ob.apply_states(c).iloc[0]                                  # the vectorised twin agrees
    assert (v["state"], v["lean"]) == (state, lean)


def test_emptied_strike_is_an_exit():
    assert ob.build_state("CE", -100, 2, 0)[0] == "Short covering"


# ── lot, calendar, gap ──────────────────────────────────────────────────────────────────
def _lot_rows(lot, extra=()):
    return pd.DataFrame([row(D3, k, "CE", lot * n, 50.0, 200, value=200 * lot * (k + 49.0) / 1e5)
                         for n, k in enumerate(range(25000, 26000, 50), 3)] + list(extra))


@pytest.mark.parametrize("lot", [65, 30, 120, 25, 1100])
def test_lot(lot):
    assert ob.infer_lot(_lot_rows(lot)) == lot


def test_lot_survives_positions_left_from_the_old_lot():
    assert ob.infer_lot(_lot_rows(65, [row(D3, 30000, "CE", 75 * 7, 1.0, 0)])) == 65


def test_lot_unknown():
    assert ob.infer_lot(pd.DataFrame()) is None


def test_holiday_moved_monthly_expiry():
    k = ob.classify_expiries([date(2026, 11, 17), date(2026, 11, 23), date(2026, 12, 1),
                              date(2026, 12, 29), date(2029, 12, 24)])
    assert k[date(2026, 11, 23)] == "monthly" and k[date(2029, 12, 24)] == "monthly"
    assert k[date(2026, 11, 17)] == "weekly" and k[date(2026, 12, 1)] == "weekly"


def test_sessions_left():
    assert ob.sessions_left(date(2026, 11, 27), date(2026, 12, 1)) == 2
    assert ob.sessions_left(date(2026, 12, 1), date(2026, 12, 1)) == 0


def test_auto_gap_reaches_the_straddle():
    g = ob.gap_choices(50.0, "NIFTY")
    assert ob.auto_gap(g, 50.0, 25600, 292, "NIFTY") == 100
    assert ob.auto_gap(g, 50.0, 25600, 1000, "NIFTY") == 200
    assert ob.auto_gap(g, 50.0, 25600, 9e9, "NIFTY") == 500
    assert ob.auto_gap(g, 50.0, 25600, np.nan, "NIFTY") == 100
    assert ob.auto_gap([], None, 100, np.nan, "X") is None


def test_ladder_and_odd_strikes():
    ks = list(range(24000, 27001, 50))
    lad = ob.ladder_strikes(ks, 25607.2, 100)
    assert len(lad) == 17 and lad[8] == 25600
    assert len(ob.ladder_strikes([412.55, 417.55, 422.55, 427.55, 432.55], 420, 5)) == 5
    assert ob.ladder_strikes([], 1, 5) == []


def test_buckets_and_drill_cover_the_days_range():
    bm = ob.bucket_map([24800 + 100 * i for i in range(17)], 25600)
    assert [list(bm.values()).count(x) for x in ("Best", "Better", "Good")] == [7, 4, 6]
    ks, add = ob.drill_strikes(bm, "Best", 25565.9, 25909.15)        # 27 Nov 2026
    assert add == [26000, 26100] and ks[0] == 25300 and ks[-1] == 26100
    assert ob.drill_strikes(bm, "Best", np.nan, None)[1] == []
    assert ob.bucket_map([], None) == {}


# ── levels ──────────────────────────────────────────────────────────────────────────────
def _day(F=1000.0, v=0.2, T=10 / 252):
    ks = np.arange(800, 1201, 10.0)
    out = []
    for k in ks:
        for side in ("CE", "PE"):
            out.append(dict(trade_date=D3, K=k, side=side, oi=10.0, d_oi=0.0, vol=5.0,
                            px=float(ob._black(F, k, T, v, side == "CE"))))
    return pd.DataFrame(out)


def test_forward_and_straddle_do_not_use_the_index_close():
    d = _day(F=1004.0)
    assert ob.forward_level(d, 1010.0) == pytest.approx(1004, abs=0.01)
    k, s = ob._straddle(d, 1004.0)
    assert k == 1000 and 0 < s < 60


def test_no_straddle_from_a_far_strike():
    d = _day()
    assert np.isnan(ob._straddle(d[d["K"] >= 1150], 1000.0)[1])


def test_iv_round_trip_and_impossible_prices():
    iv = ob.implied_vol([float(ob._black(1000, k, 0.04, 0.2, True)) for k in (950, 1000, 1080)],
                        1000.0, [950, 1000, 1080], 0.04, True)
    assert iv == pytest.approx(20, abs=0.05)
    assert np.isnan(ob.implied_vol([10.0], 1000.0, 900.0, 0.04, True)).all()     # under intrinsic
    assert np.isnan(ob.implied_vol([10.0], 1000.0, 1000.0, np.nan, True)).all()  # expiry day


def test_iv_pressure_ignores_a_pure_index_move():
    a = _day(F=1000.0).assign(trade_date=D2)
    b = _day(F=1012.0)
    c = ob.add_iv(pd.concat([a, b]), {D2: 1000.0, D3: 1012.0}, {D2: 10 / 252, D3: 10 / 252})
    p = c.loc[(c["trade_date"] == D3) & c["K"].between(950, 1050), "ivp"]
    assert p.abs().max() < 0.2 and c.loc[c["trade_date"] == D2, "ivp"].isna().all()


def test_max_pain_matches_brute_force():
    rng = np.random.default_rng(1)
    d = pd.DataFrame([dict(K=k, side=s, oi=float(rng.integers(0, 1000)))
                      for k in range(100, 200, 5) for s in ("CE", "PE")])
    pay = {p: sum(r.oi * max((p - r.K) if r.side == "CE" else (r.K - p), 0) for r in d.itertuples())
           for p in sorted(set(d["K"]))}
    assert ob.max_pain(d) == min(pay, key=pay.get)
    assert np.isnan(ob.max_pain(d[d["side"] == "CE"]))


# ── flow ────────────────────────────────────────────────────────────────────────────────
def _states():
    rows = []
    for d, o, p in ((D1, 6500, 10.0), (D2, 13000, 5.0), (D3, 9750, 8.0)):
        rows += [row(d, 100, "CE", o, p), row(d, 100, "PE", 6500, 4.0)]
    return ob.apply_states(chain(rows, 65))


def test_bull_bear_and_driver():
    s = _states()
    bb = ob.bull_bear(s).set_index("trade_date")
    assert bb.loc[D2, "bear"] == 100 and bb.loc[D2, "bull"] == 0      # call writers in
    assert bb.loc[D3, "bull"] == 50                                   # call writers out
    nd = ob.net_driver(s).set_index("trade_date")
    assert nd.loc[D2, "code"] == "CW+" and nd.loc[D2, "lean"] == -1
    assert nd.loc[D3, "level"] - nd.loc[D2, "level"] == -50


def test_flow_tables_survive_one_sided_and_empty_chains():
    s = _states()
    one = s[s["side"] == "CE"]
    assert len(ob.net_driver(one)) and len(ob.strike_table(one[one["trade_date"] == D3], [100.0]))
    e = s.iloc[:0]
    assert ob.net_driver(e).empty and ob.bull_bear(e).empty and ob.day_flow(e).empty
    assert len(ob.bucket_table(one, {100.0: "Best"}, 100.0)) == 1
    assert ob.unusual_cells(e, [100.0], {"CE": 1.0}, 65).empty


def test_unusual_needs_size_ratio_and_share():
    s = _states()
    d = s[s["trade_date"] == D2]
    hit = ob.unusual_cells(d, [100.0], {"CE": 20 * 65, "PE": 20 * 65}, 65, min_lots=50)
    assert hit["side"].tolist() == ["CE"] and hit["ratio"].iloc[0] == 5
    assert ob.unusual_cells(d, [100.0], {"CE": 60 * 65, "PE": 1}, 65, min_lots=50).empty
    assert ob.unusual_cells(d, [100.0], {"CE": 20 * 65}, 65, min_lots=500).empty
    assert ob.unusual_cells(d, [100.0], {"CE": np.nan, "PE": 0.0}, 65).empty


def test_verdict_words():
    assert "range expected" in ob.strike_verdict(-1, 1, "Short build-up", "Short build-up")
    assert "bullish (both" in ob.strike_verdict(1, 1, "Long build-up", "Short build-up")
    assert ob.strike_verdict(0, 0) == "⚪ quiet"


# ── end to end on a throw-away database ─────────────────────────────────────────────────
@pytest.fixture
def board_db(temp_db):
    from src.data.repository import upsert_fno_bhavcopy, upsert_index_data
    exp = date(2026, 12, 1)
    days, idx = [d.date() for d in (D1, D2, D3)], (25819.25, 25884.5, 25607.2)
    f, i = [], []
    for n, (d, u) in enumerate(zip(days, idx)):
        prev = idx[n - 1] if n else 25349.65
        i.append(dict(trade_date=d, index_name="Nifty 50", open_val=u, high_val=u + 20, low_val=u - 20,
                      close_val=u, prev_close=prev, points_chg=u - prev, pct_chg=0.0, volume=0, turnover_cr=0.0,
                      pe_ratio=0.0, pb_ratio=0.0, div_yield=0.0))
        for k in range(24000, 27001, 50):
            for side in ("CE", "PE"):
                px = float(ob._black(u, k, (4 - n) / 252, 0.16, side == "CE"))
                if px < 0.05:
                    continue
                f.append(dict(trade_date=d, instrument="OPTIDX", symbol="NIFTY", expiry_date=exp, strike_price=float(k),
                              option_type=side, open_price=px, high_price=px, low_price=px, close_price=px,
                              settle_price=99999.0, contracts=500, value_lacs=500 * 65 * (k + px) / 1e5,
                              open_interest=6500 * (n + 1), chg_in_oi=6500))
        f.append(dict(trade_date=d, instrument="FUTIDX", symbol="NIFTY", expiry_date=date(2026, 12, 29), strike_price=0.0,
                      option_type="XX", open_price=u, high_price=u, low_price=u, close_price=u + 90, settle_price=prev,
                      contracts=100, value_lacs=1.0, open_interest=650000, chg_in_oi=0))
    upsert_index_data(pd.DataFrame(i))
    for d in days:
        upsert_fno_bhavcopy(pd.DataFrame([r for r in f if r["trade_date"] == d]))
    return days


def test_board_end_to_end(board_db):
    b = ob.get_board(board_db[-1], "NIFTY", date(2026, 12, 1))
    h = ob.headline(b, ob.apply_states(b["chain"]))
    assert b["lot"] == 65 and b["gap"] == 100 and b["center"] == 25600
    assert h["spot"] == 25607.2 and h["F"] == pytest.approx(25607.2, abs=1) and h["left"] == 2
    assert h["iv"] == pytest.approx(16, abs=0.3)
    assert h["put_wall"]["K"] <= h["spot"] <= h["call_wall"]["K"]
    assert ob.get_board(board_db[-1], "NIFTY", date(2031, 1, 1)) == {}


def test_board_is_point_in_time(board_db):
    """A replayed date must not see later rows."""
    b = ob.get_board(board_db[1], "NIFTY", date(2026, 12, 1))
    assert b["chain"]["trade_date"].max() == D2 and b["futures"]["trade_date"].max() == D2


def test_board_without_an_index_close_uses_the_options_level(board_db):
    from src.data.repository import get_repository
    with get_repository()._cm.connect() as c:
        c.execute("DELETE FROM index_data WHERE trade_date = ?", [board_db[-1]])
    b = ob.get_board(board_db[-1], "NIFTY", date(2026, 12, 1))
    r = b["summary"].iloc[-1]
    assert r["spot_src"] == "options" and r["spot"] == pytest.approx(25607.2, abs=1)


def test_chain_spot_is_todays_close_not_settle(board_db):
    from src.analytics.fno_expiry import get_index_options_chain
    c = get_index_options_chain(board_db[-1], "NIFTY", date(2026, 12, 1))
    assert c["spot_price"].iloc[0] == 25697.2


def _ca(sym, kind, d, f=1.0):
    from src.data.repository import get_repository
    with get_repository()._cm.connect() as c:
        c.execute("INSERT INTO corp_actions (symbol, series, subject, ex_date, kind, dividend, share_factor) "
                  "VALUES (?, 'EQ', ?, ?, ?, 0, ?)", [sym, kind, d, kind, f])


def _eq(d, sym, o, prev):
    return dict(trade_date=d, symbol=sym, series="EQ", prev_close=prev, open_price=o, high_price=o, low_price=o,
                last_price=o, close_price=o, avg_price=o, ttl_trd_qnty=1, turnover_lacs=1.0, no_of_trades=1,
                deliv_qty=1, deliv_per=1.0)


def test_everything_that_changes_units_is_an_adjustment(temp_db):
    from src.data.repository import upsert_daily_data
    for sym, kind, f in (("SPL", "SPLIT", 2.0), ("DEM", "DEMERGER", 1.0), ("RIG", "RIGHTS", 1.0), ("DIV", "DIVIDEND", 1.0)):
        _ca(sym, kind, D2.date(), f)
    upsert_daily_data(pd.DataFrame([_eq(D3.date(), "TAT", 400.0, 660.0), _eq(D3.date(), "FALL", 85.0, 100.0)]))
    a = ob.adjustments(D1.date(), D3.date())
    assert set(a) == {"SPL", "DEM", "RIG", "TAT"} and a["TAT"] == D3.date()
    assert ob.adjustments(D2.date(), D3.date(), "SPL") == {}             # on or before the start: outside


def test_previous_close_is_blanked_even_when_the_ex_date_is_a_holiday():
    sp = pd.DataFrame({"prev": [1.0, 2.0]}, index=[D1, D3])
    out = ob.blank_prev(sp, D2.date())
    assert out["prev"].isna().tolist() == [False, True] and sp["prev"].notna().all()
    assert ob.blank_prev(sp, None) is sp


def test_ex_date_session_names_nobody(temp_db):
    from src.data.repository import upsert_daily_data, upsert_fno_bhavcopy
    exp = date(2026, 12, 29)
    for d, u in ((D1, 2000.0), (D2, 1000.0), (D3, 990.0)):
        upsert_daily_data(pd.DataFrame([_eq(d.date(), "AAA", u, 2000.0 if d == D2 else u + 10)]))
        upsert_fno_bhavcopy(pd.DataFrame([dict(
            trade_date=d.date(), instrument="OPTSTK", symbol="AAA", expiry_date=exp, strike_price=float(k), option_type=o,
            open_price=20.0, high_price=20.0, low_price=20.0, close_price=20.0 + u / 1000, settle_price=1.0, contracts=100,
            value_lacs=100 * 500 * (k + 20) / 1e5, open_interest=50_000 + int(u) * 500, chg_in_oi=9_999_500)
            for k in range(900, 1101, 10) for o in ("CE", "PE")]))
    _ca("AAA", "BONUS", D2.date(), 2.0)
    b = ob.get_board(D2.date(), "AAA", exp)
    s = ob.apply_states(b["chain"])
    h = ob.headline(b, s)
    assert b["adjusted"] == D2.date() and set(s["state"]) == {"Unclear"} and np.isnan(h["prev"])
    assert np.isnan(h["d_call"]) and (ob.bucket_table(s, ob.bucket_map(b["ladder"], b["center"]), b["center"])["Today"] == "—").all()
    n = ob.get_board(D3.date(), "AAA", exp)
    assert n["chain"]["trade_date"].min() == D2 and n["yard"] == {}
    scan = ob.get_stock_option_scan(D2.date())
    assert np.isnan(scan["Day %"].iloc[0]) and np.isnan(scan["Call OI change %"].iloc[0]) and "bonus" in scan["Note"].iloc[0]


def test_held_sessions_are_counted_not_estimated(board_db):
    from src.data.repository import get_repository
    with get_repository()._cm.connect() as c:                          # 26 Nov turned out to be a holiday
        c.execute("DELETE FROM index_data WHERE trade_date = ?", [D2.date()])
    ob._CAL.clear()
    assert ob.sessions_left(D1, D3) == 1
    assert ob.sessions_left(D1, date(2026, 12, 1)) == 3                 # 27 held + 30 Nov, 1 Dec estimated
    assert ob.sessions_left(D3, D1) == 0
    ob._CAL.clear()


def test_thin_chain_borrows_a_lot_instead_of_guessing():
    t = _lot_rows(65).assign(trade_date=D3, contracts=0)
    assert ob.contract_lot(t) is None
    few = pd.concat([_lot_rows(65).assign(trade_date=D2), t])
    assert ob.contract_lot(few) == 65


def test_ladder_away_from_the_money_is_said(board_db):
    from src.data.repository import get_repository
    with get_repository()._cm.connect() as c:
        c.execute("UPDATE fno_bhavcopy SET open_interest = 0 WHERE strike_price BETWEEN 24800 AND 26400 AND instrument = 'OPTIDX'")
    b = ob.get_board(board_db[-1], "NIFTY", date(2026, 12, 1))
    assert b["off_money"]


# ── lot of a thin far month (IDEA Feb-2027 on 25 Nov 2026: front lot 71,475, its own 36,125) ──
def _thin_far_month():
    lot = 36125
    opts = pd.DataFrame([row(D1, 12.0, "CE", lot * n, 0.5, vol=0, value=0.0) for n in (3, 7, 11, 17, 4, 9)]
                        + [row(D1, 11.0, "PE", lot * 5, 0.6, vol=2, value=2 * lot * 11.6 / 1e5)])
    opts["trade_date"] = pd.to_datetime(opts["trade_date"])
    fut = pd.DataFrame([dict(trade_date=D1, expiry_date=pd.Timestamp("2027-02-23"), close_price=11.93,
                             open_interest=lot * 86, chg_in_oi=0, contracts=105,
                             value_lacs=105 * lot * 12.0 / 1e5)])
    return opts, fut


def test_thin_far_month_takes_its_own_lot_with_its_future():
    opts, fut = _thin_far_month()
    assert ob.contract_lot(opts) is None                  # under 3 traded rows: not alone
    assert ob.contract_lot(opts, fut) == 36125            # with the same expiry's future


def test_thin_far_month_without_a_future_stays_unknown():
    opts, fut = _thin_far_month()
    assert ob.contract_lot(opts, fut.assign(contracts=0)) is None


def test_lot_revised_mid_contract_follows_today():
    old, new = 3100, 1550
    rows = [row(D1, 300 + i, "CE", old * (i + 2), 5.0, vol=10, value=10 * old * (305 + i) / 1e5) for i in range(4)]
    rows += [row(D2, 300 + i, "CE", new * (2 * i + 3), 5.0, vol=0, value=0.0) for i in range(6)]
    rows += [row(D2, 310, "PE", new * 5, 4.0, vol=2, value=2 * new * 314 / 1e5)]
    r = pd.DataFrame(rows)
    r["trade_date"] = pd.to_datetime(r["trade_date"])
    assert ob.contract_lot(r) == new


def test_ranking_on_a_contracts_first_session():
    c = ob.apply_states(chain([row(D3, k, sd, 6500 * 3, 10.0, chg=6500 * 3) for k in (100, 110, 120, 130, 140)
                               for sd in ("CE", "PE")]))
    c["iv"] = np.nan
    sm = pd.DataFrame(dict(trade_date=[D3], spot=[120.0], left=[20]))
    r = ob.ranked_cells(c, sm, {}, 10.0, 65, [D3], "oi", 8, 1)
    assert len(r) == 10
