"""Index Prediction inputs: one test per fault found in the Dec-2026 audit."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import src.analytics.index_prediction as ip

D0, D1 = date(2026, 11, 26), date(2026, 11, 27)
DEC, JAN, WK = date(2026, 12, 29), date(2027, 1, 25), date(2026, 12, 1)


def r(inst, exp, px, oi=65_000, vol=5_000, k=0.0, ot="XX", settle=99_999.0, chg=0):
    return dict(instrument=inst, expiry_date=exp, option_type=ot, strike_price=float(k), open_price=px, high_price=px,
                low_price=px, close_price=px, settle_price=settle, contracts=vol, value_lacs=1.0, open_interest=oi, chg_in_oi=chg)


def futs(near=25699.3, nxt=25853.3, vol=5_000, vol2=5_000):
    return pd.DataFrame([r("FUTIDX", DEC, near, vol=vol), r("FUTIDX", JAN, nxt, vol=vol2)])


# ── carry ───────────────────────────────────────────────────────────────────────────────
def test_carry_is_next_over_near_and_never_settle():
    c = ip._futures_carry(futs(), D1, D1, 25607.2)
    assert c["price"] == 25699.3 and c["pts"] == pytest.approx(154)
    assert c["ann"] == pytest.approx(154 / 25699.3 * 36500 / 27) and c["basis"] == pytest.approx(92.1)


def test_untraded_month_is_skipped_and_one_month_falls_back_to_basis():
    before = date(2026, 7, 31)
    c = ip._futures_carry(futs(vol2=0), before, before, 25607.2)
    assert c["pts"] == pytest.approx(92.1)
    assert c["ann"] == pytest.approx(92.1 / 25607.2 * 36500 / (DEC - before).days)
    # since the closing auction the index close and the futures close are different moments
    assert ip._futures_carry(futs(vol2=0), D1, D1, 25607.2)["ann"] is None
    assert ip._futures_carry(futs(vol=0, vol2=0), D1, D1, 25607.2)["price"] is None


def test_fallback_needs_a_week_and_implausible_carry_is_dropped():
    near = pd.DataFrame([r("FUTIDX", date(2026, 7, 28), 25500.0)])
    assert ip._futures_carry(near, date(2026, 7, 24), date(2026, 7, 24), 25607.2)["ann"] is None
    assert ip._futures_carry(futs(nxt=29000.0), D1, D1, 25607.2)["ann"] is None
    assert ip._futures_carry(pd.DataFrame(), D1, D1, 1.0)["ann"] is None


def test_carry_signal_has_no_direction():
    s = ip._sig_carry(12.0, 200.0)
    assert s.direction == 0 and s.score == 0.0


# ── option premium change ───────────────────────────────────────────────────────────────
def _opts(px, oi, vol=20_000, settle=99_999.0):
    return pd.DataFrame([r("OPTIDX", WK, px, oi, vol, 25_600, "CE", settle), r("OPTIDX", WK, px, oi, vol, 25_600, "PE", settle)])


def test_premium_change_is_against_yesterdays_stored_close():
    s = ip._sig_opt_oi_premium(_opts(120.0, 200_000), _opts(100.0, 100_000))
    assert "Straddle" in s.name                                        # both up; settle says both down
    s = ip._sig_opt_oi_premium(_opts(80.0, 200_000, settle=1.0), _opts(100.0, 100_000))
    assert "Range Play" in s.name


def test_strike_that_did_not_trade_yesterday_has_no_premium_change():
    assert ip._sig_opt_oi_premium(_opts(120.0, 200_000), _opts(100.0, 100_000, vol=0)) is None
    assert ip._sig_opt_oi_premium(_opts(120.0, 200_000), pd.DataFrame()) is None


def test_max_pain_matches_brute_force():
    rng = np.random.default_rng(3)
    d = pd.DataFrame([r("OPTIDX", WK, 1.0, int(rng.integers(0, 9999)), 1, k, o) for k in range(25_000, 26_000, 50) for o in ("CE", "PE")])
    ks = sorted(d["strike_price"].unique())
    pay = [sum(x.open_interest * max((p - x.strike_price) if x.option_type == "CE" else (x.strike_price - p), 0)
               for x in d.itertuples()) for p in ks]
    assert ip._compute_key_levels(d, 25_500.0).max_pain == ks[int(np.argmin(pay))]


# ── range to expiry ─────────────────────────────────────────────────────────────────────
def test_straddle_sits_where_the_options_are_not_at_the_auction_close():
    from src.analytics.options_board import _black
    F, rows = 26_039.0, []
    for k in range(25_500, 26_601, 50):
        for o in ("CE", "PE"):
            rows.append(r("OPTIDX", WK, float(_black(F, k, 1 / 252, 0.15, o == "CE")), vol=100, k=k, ot=o))
    w = ip._compute_weekly_range(pd.DataFrame(rows), 26_150.0, 0.9, date(2026, 11, 30), True)
    assert w["wk_straddle_pts"] < 220                                   # at 26,150 it would hold ~111 points of intrinsic
    dead = pd.DataFrame(rows).assign(contracts=0)
    assert ip._compute_weekly_range(dead, 26_150.0, 0.9, date(2026, 11, 30), True)["wk_straddle_pts"] is None


def test_key_driver_must_come_from_a_family_that_votes():
    sig = [ip.IndexSignal("c", "Carry", 1, 9.0, "carry said", "", ""), ip.IndexSignal("f", "Futures OI", 1, 1.0, "futures said", "", "")]
    v = ip._compute_verdict(9.0, sig, None, None, 10, 25_000.0, ip.IndexKeyLevels(), ip.MarketContext(trade_date=D1))
    assert v[4] == "futures said"


# ── whole engine on a throw-away database ───────────────────────────────────────────────
@pytest.fixture
def engine_db(temp_db):
    from src.data.repository import upsert_index_data
    days = [d.date() for d in pd.bdate_range("2026-09-01", "2026-11-27") if d.date() not in (date(2026, 11, 24),)]
    rng = np.random.default_rng(5)
    px = 25_000 * np.cumprod(1 + rng.normal(0, 0.007, len(days)))
    rows = []
    for n, d in enumerate(days):
        p = px[n - 1] if n else px[0]
        for nm in ("Nifty 50", "Nifty Bank", "Nifty Financial Services", "Nifty Midcap Select"):
            rows.append(dict(trade_date=d, index_name=nm, open_val=p, high_val=max(p, px[n]) + 20, low_val=min(p, px[n]) - 20,
                             close_val=px[n], prev_close=p, points_chg=px[n] - p, pct_chg=(px[n] / p - 1) * 100, volume=1000,
                             turnover_cr=1.0, pe_ratio=20.0, pb_ratio=3.0, div_yield=1.0))
    upsert_index_data(pd.DataFrame(rows))
    from src.analytics import options_board as ob
    ob._CAL.clear()
    yield dict(zip(days, px))
    ob._CAL.clear()


def _store(d, rows):
    from src.data.repository import upsert_fno_bhavcopy
    upsert_fno_bhavcopy(pd.DataFrame([{**x, "trade_date": d, "symbol": "NIFTY"} for x in rows]))


def _chain(exp, spot, vol=2_000):
    k0 = round(spot / 50) * 50
    return [r("OPTIDX", exp, 100.0, 6_500_000, vol, k0 + 50 * i, o) for i in range(-6, 7) for o in ("CE", "PE")]


def _predict(d):
    return ip.get_index_prediction_for(d, "NIFTY", persist=False)


def test_settlement_session_cannot_vote_a_build(engine_db):
    nov = date(2026, 11, 23)
    d0, d1 = date(2026, 11, 20), nov
    for d, a, b in ((d0, 10_000_000, 2_000_000), (d1, 4_000_000, 9_000_000)):
        s = engine_db[d]
        _store(d, [r("FUTIDX", nov, s, a), r("FUTIDX", DEC, s + 90, b)] + _chain(WK, s))
    p = _predict(d1)
    f = [x for x in p.signals if x.category == "Futures OI"][0]
    assert abs(f.score) <= 1.0 and "N/A" in f.name                       # was +-3 "Fresh ... Buildup"


def test_expiry_after_a_weekend_is_the_next_session_but_is_not_pinned(engine_db):
    mon = date(2026, 11, 23)
    d = date(2026, 11, 20)
    _store(d, [r("FUTIDX", DEC, engine_db[d] + 90)] + _chain(mon, engine_db[d]))
    p = _predict(d)
    assert p.sessions_to_expiry == 1 and "Next session is an expiry" in p.key_risk
    assert "expiry pin" not in p.move_basis


def test_missing_index_close_is_said(engine_db):
    from src.data.repository import get_repository
    _store(D1, [r("FUTIDX", DEC, engine_db[D1] + 90)] + _chain(WK, engine_db[D1]))
    with get_repository()._cm.connect() as c:
        c.execute("DELETE FROM index_data WHERE trade_date = ?", [D1])
    p = _predict(D1)
    assert "not in yet" in p.note and "26 Nov" in p.note


# ── record ──────────────────────────────────────────────────────────────────────────────
def _log(d, spot, direction, created, lo=0.0, hi=1e9):
    from src.data.repository import get_repository
    with get_repository()._cm.connect() as c:
        c.execute("INSERT INTO prediction_log (trade_date, fno_symbol, direction_pred, composite_score, spot_close, range_low, "
                  "range_high, outcome_filled, created_at) VALUES (?, 'NIFTY', ?, 1.0, ?, ?, ?, FALSE, ?)",
                  [d, direction, spot, lo, hi, created])


def test_record_is_regraded_and_splits_live_from_replayed(engine_db):
    days = sorted(engine_db)
    for i, d in enumerate(days[:-1]):
        good = i >= 10                                                    # ten rows carry another day's level
        up = engine_db[days[i + 1]] > engine_db[d]
        live = i % 2 == 0
        _log(d, engine_db[d] if good else engine_db[d] * 1.01, "UP" if up else "DOWN",
             datetime.combine(d, datetime.min.time()).replace(hour=20) if live else datetime(2026, 12, 15))
    a = ip.get_engine_accuracy(min_n=20, fno_symbol="NIFTY")
    assert a["n"] == len(days) - 11 and a["sign_hit"] == 100.0
    assert a["n_dir_live"] == sum(1 for i in range(10, len(days) - 1) if i % 2 == 0)
    c = ip.get_range_coverage("NIFTY", min_n=20)
    assert c["cov_all"] == 100.0 and c["n_live"] == a["n_live"]


def test_row_written_after_the_next_open_is_not_live(engine_db):
    days = sorted(engine_db)
    for d, nx in zip(days[:-1], days[1:]):
        _log(d, engine_db[d], "UP", datetime.combine(nx, datetime.min.time()).replace(hour=9, minute=16))
    assert ip.get_engine_accuracy(min_n=20, fno_symbol="NIFTY")["n_live"] == 0


def test_history_is_cut_before_the_limit(engine_db):
    from src.data.repository import get_repository
    days = sorted(engine_db)
    with get_repository()._cm.connect() as c:
        for d in days:
            c.execute("INSERT INTO prediction_log (trade_date, fno_symbol, outcome_filled) VALUES (?, 'NIFTY', TRUE)", [d])
    h = get_repository().get_filled_predictions("NIFTY", limit=5, before=days[10])
    assert pd.to_datetime(h["trade_date"]).dt.date.tolist() == days[9:4:-1]
    assert len(get_repository().get_filled_predictions("NIFTY", limit=5)) == 5


def test_failed_store_is_reported_not_swallowed(engine_db, monkeypatch):
    from src.data import repository as R
    _store(D1, [r("FUTIDX", DEC, engine_db[D1] + 90)] + _chain(WK, engine_db[D1]))
    ok = ip.get_index_prediction_for(D1, "NIFTY", persist=True)
    assert ok.stored
    monkeypatch.setattr(R.MarketDataRepository, "upsert_prediction", lambda *a: (_ for _ in ()).throw(IOError("locked")))
    assert not ip.get_index_prediction_for(D1, "NIFTY", persist=True).stored


def test_support_is_never_above_the_price_nor_resistance_below_it():
    """Bank Nifty 29 Dec 2026: heaviest put AND call sat at 65,000 with the index at 62,850; the card said "S: 65,000"."""
    rows = [r("OPTIDX", JAN, 1.0, oi, 1, k, o) for k, o, oi in (
        (65_000, "PE", 900), (62_000, "PE", 500), (60_000, "PE", 700), (65_000, "CE", 900), (61_000, "CE", 950), (63_000, "CE", 400))]
    lv = ip._compute_key_levels(pd.DataFrame(rows), 62_850.0)
    assert lv.top_put_strike == 65_000                                 # the engine's own strike is left as it was
    assert lv.support == ((60_000.0, 700), (62_000.0, 500))
    assert lv.resistance == ((65_000.0, 900), (63_000.0, 400))
    none = ip._compute_key_levels(pd.DataFrame(rows[:1]), 62_850.0)
    assert none.support == () and none.resistance == ()
