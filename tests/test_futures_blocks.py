"""Futures money by session (ranked box): one test per trap."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics import futures_blocks as fx

D = list(pd.bdate_range("2026-01-05", periods=80))
NOV, DEC, JAN = (pd.Timestamp(x) for x in ("2026-01-27", "2026-02-24", "2026-03-31"))


def row(sym, d, e, oi, px, vol=100):
    return dict(symbol=sym, trade_date=d, expiry_date=e, close_price=px, contracts=vol, open_interest=oi)


def test_kind_of():
    assert fx.kind_of(10, 1.0) == "long build"
    assert fx.kind_of(10, -1.0) == "short build"
    assert fx.kind_of(-10, 1.0) == "short covering"
    assert fx.kind_of(-10, -1.0) == "long unwind"
    assert fx.kind_of(10, 0.01) == "unclear"          # under the price floor
    assert fx.kind_of(10, np.nan) == "unclear"        # did not trade on both days
    assert fx.kind_of(0, 1.0) is None


def test_expired_month_is_not_closed_and_new_month_is_new():
    d0, d1, d2 = D[:3]
    e0 = d1                                             # expires on d1
    raw = pd.DataFrame([row("A", d0, e0, 1000, 100), row("A", d0, DEC, 500, 101),
                        row("A", d1, e0, 900, 102), row("A", d1, DEC, 700, 103),
                        row("A", d2, DEC, 720, 104), row("A", d2, JAN, 50, 105)])
    f = fx.flows_from_rows(raw, D[:3]).set_index("trade_date")
    assert d0 not in f.index                            # nothing to compare with
    assert f.at[d1, "d_oi"] == (900 - 1000) + (700 - 500)
    assert bool(f.at[d1, "expiry_day"])
    # the expiring month is gone on d2: it is not 'closed'; JAN is new in full
    assert f.at[d2, "d_oi"] == (720 - 700) + 50
    # price on the expiry day = the month that does not expire
    assert f.at[d1, "px"] == 103 and f.at[d1, "d_px_pct"] == pytest.approx(100 * (103 / 101 - 1))
    assert f.at[d2, "cr"] == pytest.approx(70 * 104 / 1e7)


def test_no_row_the_session_before_gives_no_block_and_ex_date_is_left_out():
    d0, d1, d2, d3 = D[:4]
    raw = pd.DataFrame([row("A", d0, DEC, 100, 10), row("A", d2, DEC, 120, 11), row("A", d3, DEC, 130, 12),
                        row("B", d0, DEC, 100, 10), row("B", d1, DEC, 150, 5)])
    f = fx.flows_from_rows(raw, D[:4], adjusted={("B", d1)})
    assert set(zip(f["symbol"], f["trade_date"])) == {("A", d3)}


def test_untraded_month_has_no_side():
    d0, d1 = D[:2]
    raw = pd.DataFrame([row("A", d0, DEC, 100, 10), row("A", d1, DEC, 200, 11, vol=0)])
    f = fx.flows_from_rows(raw, D[:2])
    assert f["kind"].iloc[0] == "unclear" and np.isnan(f["d_px_pct"].iloc[0])


def _sess(nets, expiry=(), gap=()):
    days = D[:len(nets)]
    flows = pd.DataFrame([dict(symbol="A", trade_date=d, d_oi=1, cr=v, px=1.0, d_px_pct=1.0 if v > 0 else -1.0,
                               kind="long build" if v > 0 else "long unwind", expiry_day=i in expiry)
                          for i, (d, v) in enumerate(zip(days, nets))])
    return fx.with_yardstick(fx.bucket_sessions(flows, lambda d: ["A"], days, [D[i - 1] for i in gap]))


def test_yardstick_needs_30_ordinary_sessions_and_skips_expiry_and_gaps():
    nets = [10.0] * 40
    nets[35] = 1000.0                                   # expiry: huge, must not enter the yardstick
    s = _sess(nets, expiry={35})
    assert s["x"].iloc[:30].isna().all() and s["x"].iloc[30] == pytest.approx(1.0)
    assert np.isnan(s["x"].iloc[35])
    assert s["typical"].iloc[36:].eq(10.0).all()


def test_yardstick_restarts_when_the_bucket_changes_size():
    # Midcap Select 30 Sep 2026: 'Top' went 5 -> 2 stocks; the 5-stock median must not judge it
    s = fx.bucket_sessions(pd.DataFrame(columns=fx._FLOW_COLS), lambda d: ["A"], D[:71])
    s["have"], s["net"] = 1, [100.0] * 40 + [10.0] * 31
    s["members"] = [5] * 40 + [2] * 31
    y = fx.with_yardstick(s)
    assert y["x"].iloc[40:70].isna().all()              # 30 sessions, the last with 29 before it since the re-cut: no yardstick
    assert y["typical"].iloc[70] == pytest.approx(10.0) and y["x"].iloc[70] == pytest.approx(1.0)
    s["members"] = 5                                    # same size, other names: one yardstick
    assert fx.with_yardstick(s)["x"].iloc[40] == pytest.approx(0.1)


def test_yardstick_is_point_in_time():
    nets = list(np.random.default_rng(1).uniform(1, 50, 70))
    a, b = _sess(nets[:50]), _sess(nets)
    pd.testing.assert_series_equal(a["x"], b["x"].iloc[:50])


def test_ranking_rules():
    nets = [10.0] * 34 + [40.0, -40.0, 30.0, 500.0, 0.5, 40.0]
    s = _sess(nets, expiry={37})
    days = s["trade_date"].iloc[30:]
    r = fx.ranked(s, days)
    assert D[37] not in set(r["trade_date"])           # expiry never ranked
    assert D[38] not in set(r["trade_date"])           # under ₹1 Cr
    assert list(r["trade_date"].iloc[:3]) == [D[39], D[35], D[34]]   # ties: newer first
    assert list(r["rank"]) == list(range(1, len(r) + 1))
    assert set(fx.ranked(s, days, side="bear")["trade_date"]) == {D[35]}
    assert fx.ranked(s, days, by="cr")["trade_date"].iloc[0] in (D[39], D[35], D[34])
    u = fx.unusual(s, days)
    assert list(u["trade_date"]) == [D[39], D[36], D[35], D[34]]   # 3.0x counts; expiry never


def test_session_after_missing_file_is_not_ranked():
    s = _sess([10.0] * 40, gap={35})
    assert bool(s["after_gap"].iloc[35]) and D[35] not in set(fx.ranked(s, s["trade_date"])["trade_date"])


def test_bucket_identity_and_dated_members():
    d0, d1 = D[:2]
    flows = pd.DataFrame([
        dict(symbol="A", trade_date=d1, d_oi=1, cr=5.0, px=1, d_px_pct=1.0, kind="long build", expiry_day=False),
        dict(symbol="B", trade_date=d1, d_oi=1, cr=-3.0, px=1, d_px_pct=1.0, kind="short covering", expiry_day=False),
        dict(symbol="C", trade_date=d1, d_oi=1, cr=2.0, px=1, d_px_pct=0.0, kind="unclear", expiry_day=False),
        dict(symbol="D", trade_date=d1, d_oi=1, cr=-4.0, px=1, d_px_pct=-1.0, kind="long unwind", expiry_day=False)])
    s = fx.bucket_sessions(flows, lambda d: ["A", "B", "C", "D"], [d0, d1]).set_index("trade_date")
    r = s.loc[d1]
    assert r["net"] == pytest.approx(r[list(fx.KINDS)].sum() + r["unclear"]) == pytest.approx(0.0)
    assert (r["bull"], r["bear"], r["lean"]) == (8.0, 4.0, 4.0)
    assert r["have"] == 4 and r["members"] == 4 and s.loc[d0, "have"] == 0
    # members follow the basket in force that day
    s2 = fx.bucket_sessions(flows, lambda d: ["A"] if d == d1 else ["B"], [d0, d1]).set_index("trade_date")
    assert s2.loc[d1, "net"] == 5.0


def test_verdict_two_sided():
    assert fx.verdict(172, 114) == ("bullish", True)
    assert fx.verdict(300, 20) == ("bullish", False)
    assert fx.verdict(0, 0) == ("even", False)


def test_bucket_frame_by_position_all_and_index():
    d0, d1 = D[:2]
    flows = pd.DataFrame([dict(symbol=s, trade_date=d1, d_oi=1, cr=v, px=1, d_px_pct=1.0, kind="long build",
                               expiry_day=False) for s, v in (("A", 1.0), ("B", 2.0), ("C", 4.0), ("IDX", 8.0))])
    data = dict(symbol="IDX", labels=["Top 1", "Rest 2"], flows=flows, sessions=[d0, d1], missing=[],
                baskets={d0: [["A"], ["B", "C"]], d1: [["B"], ["A", "C"]]})
    get = lambda b: fx.bucket_frame(data, b).set_index("trade_date").at[d1, "net"]   # noqa: E731
    assert (get("Top 1"), get("Rest 2"), get("All 3"), get(fx.INDEX_BUCKET)) == (2.0, 5.0, 7.0, 8.0)
    assert fx.all_label(data) == "All 3"
    sp = fx.bucket_split({lb: fx.bucket_frame(data, lb) for lb in data["labels"]})
    assert [x[0] for x in sp[d1]] == ["Top 1", "Rest 2"] and sum(x[1] for x in sp[d1]) == 7.0


def test_single_words_use_the_boards_rule_in_contracts():
    """The one-future line must say what the grid's ALL MONTHS row says: 'Quiet' under 10 contracts
    (Fin Nifty moved 4-9 contracts on many sessions and read as builds when judged in shares)."""
    d1 = D[1]
    f = pd.DataFrame([dict(symbol="FIN", trade_date=d1, d_oi=9 * 60, cr=0.1, px=100.0, d_px_pct=-1.0,
                           kind="short build", expiry_day=False, oi=50_000 * 60, vol=400),
                      dict(symbol="FIN", trade_date=D[2], d_oi=900 * 60, cr=1.0, px=100.0, d_px_pct=-1.0,
                           kind="short build", expiry_day=False, oi=50_000 * 60, vol=400)])
    w = fx.single_words(f, "FIN", lot=60)
    assert list(w["word"]) == ["Quiet", "Short build-up"]
    assert list(w["word_lean"]) == [0, -1] and list(w["contracts"]) == [9.0, 900.0]
