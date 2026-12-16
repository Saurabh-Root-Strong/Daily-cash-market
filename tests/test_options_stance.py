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


# ── stocks: monthly contracts, corporate actions ─────────────────────────────────────────
def test_stock_gets_three_monthlies_and_no_week_row():
    et = _et([(date(2026, 12, 29), "monthly", 9, 900, 800), (date(2027, 1, 25), "monthly", 28, 90, 80),
              (date(2027, 2, 23), "monthly", 49, 9, 8)])
    assert os_.pick_rows(et) == [("near", date(2026, 12, 29)), ("next", date(2027, 1, 25)),
                                 ("far", date(2027, 2, 23))]


def test_stock_on_expiry_day_reads_the_next_two():
    et = _et([(date(2026, 12, 29), "monthly", 0, 900, 800), (date(2027, 1, 25), "monthly", 19, 90, 80),
              (date(2027, 2, 23), "monthly", 40, 9, 8)])
    assert os_.pick_rows(et) == [("near", date(2027, 1, 25)), ("next", date(2027, 2, 23))]


def test_realised_vol_skips_a_split_day():
    idx = pd.bdate_range("2026-01-01", periods=30)
    c = pd.Series(1000.0 * np.exp(np.cumsum(np.full(30, 0.01) * (-1) ** np.arange(30))), index=idx)
    c.iloc[25:] /= 5                                   # split x5 on idx[25]: the raw close falls 80%
    raw = os_.realised_vol(c, idx[-1])
    fixed = os_.realised_vol(c, idx[-1], skip={idx[25]})
    assert raw > 100 and 10 < fixed < 30


def _fake_q(frames):
    def q(sql, par=None):
        for k, v in frames.items():
            if k in sql:
                return v.copy()
        return pd.DataFrame({"d": []})
    return q


def test_unit_change_days_from_actions_and_jumps(monkeypatch):
    import src.data.repository as repo
    monkeypatch.setattr(repo, "query_dataframe", _fake_q({
        "corp_actions": pd.DataFrame({"d": [date(2026, 12, 23)]}),
        "daily_data": pd.DataFrame({"d": [date(2025, 10, 14)]})}))
    got = os_.unit_change_days("BOSCHLTD", "2025-01-01", "2026-12-31")
    assert got == {pd.Timestamp("2026-12-23"), pd.Timestamp("2025-10-14")}
    assert os_.unit_change_days("NIFTY", "2025-01-01", "2026-12-31") == set()


def test_events_name_splits_and_big_dividends_only_before_each_expiry(monkeypatch):
    import src.data.repository as repo
    monkeypatch.setattr(repo, "query_dataframe", _fake_q({"corp_actions": pd.DataFrame({
        "ex_date": [date(2026, 12, 23), date(2027, 1, 10), date(2027, 2, 5)],
        "kind": ["SPLIT", "DIVIDEND", "DIVIDEND"], "subject": ["", "", ""],
        "dividend": [np.nan, 30.0, 2.0], "share_factor": [5.0, np.nan, np.nan]})}))
    ev = os_.upcoming_events("XYZ", date(2026, 12, 15), date(2027, 2, 23), 1000.0)
    assert len(ev) == 2                                # the 0.2% dividend is not named
    near = os_.event_note(ev, date(2026, 12, 29), 1000.0)
    nxt = os_.event_note(ev, date(2027, 1, 25), 1000.0)
    assert "split ×5 ex 23 Dec" in near and "dividend" not in near
    assert "split" in nxt and "dividend ₹30 (3.0%) ex 10 Jan" in nxt
    assert os_.event_note(pd.DataFrame(), date(2027, 1, 25), 1000.0) == ""


def test_stock_texts_are_not_index_texts():
    v = os_.verdict_text("OPTSTK")
    h = os_.column_help("OPTSTK")
    assert "5 indices" not in v and "Nifty" not in h["Contract"]
    assert "Before expiry" in h and set(os_.COLUMN_HELP) <= set(h)
    assert os_.study_for("OPTSTK") is not os_.study_for("OPTIDX")


# ── next 1-2 days row ────────────────────────────────────────────────────────────────────
def test_lean_row_only_without_weeklies():
    wk = _et([(date(2026, 12, 22), "weekly", 5, 9, 9), (date(2026, 12, 29), "monthly", 9, 9, 9)])
    mo = _et([(date(2026, 12, 29), "monthly", 9, 9, 9), (date(2027, 1, 25), "monthly", 28, 9, 9)])
    gone = _et([(date(2026, 12, 15), "weekly", 0, 9, 9), (date(2026, 12, 29), "monthly", 9, 9, 9)])
    assert not os_.lean_applies(wk) and os_.lean_applies(mo)
    assert os_.lean_applies(gone)                     # the weekly expiring today is not listed tomorrow
    assert not os_.lean_applies(pd.DataFrame())


def test_book_read_sums_every_month():
    r = pd.DataFrame({"bull5": [800.0, 100.0], "bear5": [200.0, 300.0], "n_flow": [5, 5], "active": [0.05, 0.02]})
    b = os_.book_read(r)
    assert np.isclose(b["flow"], (900 - 500) / 1400) and b["lots"] == 1400 and b["word"] == "bullish"
    # ladder OI back-solved: 1000/5/0.05 = 4000 and 400/5/0.02 = 4000 -> 1400/5/8000
    assert np.isclose(b["active"], 1400 / 5 / 8000)
    assert os_.book_read(pd.DataFrame({"bull5": [np.nan], "bear5": [np.nan], "n_flow": [5],
                                       "active": [np.nan]}))["word"] == "no data"


@pytest.mark.parametrize("word,r5,want", [
    ("bullish", 0.02, "with price"), ("bullish", -0.02, "against price"), ("bearish", -0.02, "with price"),
    ("bearish", 0.001, "price flat"), ("balanced", 0.05, "no side"), ("bullish", np.nan, "—")])
def test_lean_relation_to_price(word, r5, want):
    assert os_.lean_rel(word, r5) == want


def test_iv_move_two_sessions():
    assert np.isclose(os_.iv_move(16.0), 0.16 * np.sqrt(2 / 252), rtol=0.01)
    assert np.isnan(os_.iv_move(np.nan))


def test_lean_odds_use_only_outcomes_known_that_evening():
    days = pd.bdate_range("2026-01-01", periods=60)
    lf = pd.DataFrame({"day": days, "word": "bullish", "rel": "with price", "inst": "OPTIDX",
                       "up2": [1.0] * 50 + [0.0] * 10, "mkt_up2": 0.5})
    up, n = os_.lean_odds(lf, days[49], "bullish", "with price")
    assert n == 48 and up == 1.0                      # the last 2 sessions' outcomes are not known yet
    up, n = os_.lean_odds(lf, days[-1], None, None)
    assert n == 58


# ── audit 16 Dec 2026 ────────────────────────────────────────────────────────────────────
def test_broken_premiums_are_flagged():
    assert os_.broken({"iv_rv": 0.05}) and not os_.broken({"iv_rv": 0.9})
    assert not os_.broken({"iv_rv": np.nan}) and not os_.broken({})


def test_lean_frame_drops_the_whole_weekly_era(monkeypatch):
    """Every day up to an index's last weekly row is weekly-era, even month-end days on which no
    weekly became a row (the book then misses the weekly's flows)."""
    monkeypatch.setattr(os_, "unit_change_days", lambda *a, **k: set())
    days = pd.bdate_range("2024-11-01", periods=30)
    rows = []
    for i, d in enumerate(days):
        kind = "weekly" if i in (0, 3) else "monthly"          # a weekly row on day 0 and day 3 only
        rows.append(dict(symbol="FINNIFTY", day=d, kind=kind, slot="near", left=20, spot=100.0 + i,
                         bull5=10.0, bear5=5.0, n_flow=5, active=0.05, iv=15.0))
    lf = os_.lean_frame(pd.DataFrame(rows), "OPTIDX")
    assert lf["day"].min() > days[3]                         # days 1-2 (no weekly row) dropped too


def test_roll_flag_sees_an_expiry_already_inside_the_window(monkeypatch):
    import src.data.repository as repo
    closes = pd.Series(100.0, index=pd.bdate_range("2026-11-17", "2026-11-26"))
    monkeypatch.setattr(repo, "query_dataframe", lambda sql, par=None: pd.DataFrame({"e": [date(2026, 11, 23)]}))
    assert os_._expired_lately("X", "OPTSTK", date(2026, 11, 26), closes)
    monkeypatch.setattr(repo, "query_dataframe", lambda sql, par=None: pd.DataFrame({"e": [None]}))
    assert not os_._expired_lately("X", "OPTSTK", date(2026, 11, 26), closes)
