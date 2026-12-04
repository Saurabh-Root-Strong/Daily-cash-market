"""Options Analysis — every strike-session ranked, stage yardsticks, what became of a move, and
the stage record (the Index F&O page's ranked blocks, one session = one block)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.analytics import options_board as ob

D1, D2, D3 = pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-26"), pd.Timestamp("2026-11-27")
KS = [float(k) for k in range(24_000, 26_001, 100)]          # 21 strikes, gap 100


def _states(cells: dict, days=(D1, D2, D3), base_oi: float = 10_000.0) -> pd.DataFrame:
    """A states frame: every strike-side every day, OI change 0 unless `cells` says
    {(day, K, side): d_oi}. OI accumulates."""
    rows, oi = [], {}
    for d in days:
        for k in KS:
            for sd in ("CE", "PE"):
                ch = float(cells.get((d, k, sd), 0.0))
                oi[(k, sd)] = oi.get((k, sd), base_oi) + ch
                rows.append(dict(trade_date=d, K=k, side=sd, oi=oi[(k, sd)], d_oi=ch, px=10.0,
                                 px0=9.0, d_px=1.0, vol=5_000.0, high=10.0, low=9.0, is_new=False,
                                 iv=15.0, ivp=0.6))
    return ob.apply_states(pd.DataFrame(rows))


def _summary(days=(D1, D2, D3), spots=(25_000.0, 25_000.0, 25_000.0), lefts=(4, 3, 2)) -> pd.DataFrame:
    return pd.DataFrame({"trade_date": list(days), "spot": list(spots), "left": list(lefts)})


# ── ranked_cells ────────────────────────────────────────────────────────────────────────
def test_same_size_ranks_higher_at_a_quieter_stage():
    s = _states({(D1, 25_000.0, "CE"): 3_000, (D3, 25_000.0, "CE"): 3_000})
    yards = {4: {"CE": 1_000.0, "PE": 1_000.0}, 2: {"CE": 3_000.0, "PE": 3_000.0}}
    r = ob.ranked_cells(s, _summary(), yards, 100, 1, [D1, D2, D3], "x", min_lots=100)
    assert list(r["trade_date"]) == [D1, D3]
    assert r["ratio"].tolist() == pytest.approx([3.0, 1.0])
    assert r["left"].tolist() == [4, 2]


def test_by_contracts_ignores_the_stage_and_ties_go_to_the_newer_session():
    s = _states({(D1, 25_000.0, "CE"): 3_000, (D3, 25_100.0, "PE"): -3_000, (D2, 25_000.0, "PE"): 500})
    r = ob.ranked_cells(s, _summary(), {}, 100, 1, [D1, D2, D3], "oi", min_lots=100)
    assert list(r["trade_date"]) == [D3, D1, D2]               # equal size: newer first
    assert r["ratio"].isna().all()                             # no yardstick, still ranked
    assert ob.ranked_cells(s, _summary(), {}, 100, 1, [D1, D2, D3], "x", min_lots=100).empty


def test_floor_drops_small_changes_and_caps_a_thin_yardstick():
    s = _states({(D3, 25_000.0, "CE"): 138, (D3, 25_100.0, "CE"): 60})
    r = ob.ranked_cells(s, _summary(), {2: {"CE": 2.0, "PE": 2.0}}, 100, 1, [D3], "x", min_lots=100)
    assert r["K"].tolist() == [25_000.0]                       # 60 contracts never listed
    assert r["typical"].iloc[0] == 100 and r["raw_typical"].iloc[0] == 2
    assert r["ratio"].iloc[0] == pytest.approx(1.38)           # not 69x


def test_yardstick_in_shares_is_put_in_contracts():
    s = _states({(D3, 25_000.0, "CE"): 300})
    r = ob.ranked_cells(s, _summary(), {2: {"CE": 6_500.0, "PE": 6_500.0}}, 100, 65, [D3], "x", min_lots=10)
    assert r["typical"].iloc[0] == pytest.approx(100) and r["ratio"].iloc[0] == pytest.approx(3.0)


def test_each_session_is_judged_on_its_own_ladder():
    # 24,000 is 10 strikes below a 25,000 close: off a 17-strike ladder, on a wider one,
    # and on the ladder of a session that closed near it
    s = _states({(D2, 24_000.0, "PE"): 5_000, (D3, 24_000.0, "PE"): 5_000})
    summ = _summary(spots=(25_000.0, 25_000.0, 24_050.0))
    r = ob.ranked_cells(s, summ, {}, 100, 1, [D2, D3], "oi", band=8, min_lots=100)
    assert r["trade_date"].tolist() == [D3]
    assert r["bucket"].iloc[0] == "Best" and r["center"].iloc[0] == 24_000.0
    wide = ob.ranked_cells(s, summ, {}, 100, 1, [D2, D3], "oi", band=12, min_lots=100)
    assert set(wide["trade_date"]) == {D2, D3}
    assert wide.loc[wide["trade_date"] == D2, "bucket"].iloc[0] == "Good"


def test_share_is_of_the_17_strike_ladder_and_unknown_change_is_never_ranked():
    s = _states({(D3, 25_000.0, "CE"): 1_700})
    s.loc[(s["trade_date"] == D3) & (s["K"] == 25_100.0) & (s["side"] == "CE"), "d_oi"] = np.nan
    r = ob.ranked_cells(s, _summary(), {}, 100, 1, [D3], "oi", band=10, min_lots=100)
    assert r["K"].tolist() == [25_000.0]
    oi_17 = s[(s["trade_date"] == D3) & (s["side"] == "CE") & s["K"].between(24_200, 25_800)]["oi"].sum()
    assert r["share"].iloc[0] == pytest.approx(1_700 / oi_17)


def test_iv_change_is_against_the_previous_session_and_a_missing_file_is_flagged():
    s = _states({(D1, 25_000.0, "CE"): 500, (D3, 25_000.0, "CE"): 500})
    s.loc[s["trade_date"] == D3, "iv"] = 16.5
    gone = s[s["trade_date"] != D2]                            # D2 had no file
    r = ob.ranked_cells(gone, _summary(), {}, 100, 1, [D1, D3], "oi", min_lots=100, missing=[D2])
    d3 = r[r["trade_date"] == D3].iloc[0]
    assert np.isnan(d3["d_iv"]) and bool(d3["after_gap"])      # never against D1's IV
    r2 = ob.ranked_cells(s, _summary(), {}, 100, 1, [D3], "oi", min_lots=100)
    assert r2["d_iv"].iloc[0] == pytest.approx(1.5) and not r2["after_gap"].iloc[0]


def test_empty_inputs():
    assert ob.ranked_cells(_states({}).iloc[:0], _summary(), {}, 100, 1, [D3]).empty
    assert ob.ranked_cells(_states({}), _summary(), {}, 100, 1, [D3], "oi").empty   # nothing moved
    assert list(ob.ranked_cells(_states({}), _summary(), {}, 100, 1, []).columns) == ob._RANK_COLS


# ── taken_back ──────────────────────────────────────────────────────────────────────────
def test_opened_then_partly_closed():
    s = _states({(D1, 25_000.0, "CE"): 1_000, (D2, 25_000.0, "CE"): -600})
    tb = ob.taken_back(s, 25_000.0, "CE", D1, 1_000)
    assert tb["left"] == pytest.approx(0.4) and tb["t"] == D2 and tb["t0"] is None
    assert tb["tn"] == D3 and tb["now"] - tb["end"] == -600


def test_closed_then_refilled_past_the_start():
    s = _states({(D1, 25_000.0, "PE"): -1_000, (D2, 25_000.0, "PE"): 400, (D3, 25_000.0, "PE"): 900})
    tb = ob.taken_back(s, 25_000.0, "PE", D1, -1_000)
    assert tb["left"] == pytest.approx(-0.3) and tb["t"] == D3 and tb["t0"] == D3


def test_nothing_after_or_no_change_says_nothing():
    s = _states({(D3, 25_000.0, "CE"): 1_000})
    assert ob.taken_back(s, 25_000.0, "CE", D3, 1_000) is None
    assert ob.taken_back(s, 25_000.0, "CE", D1, 0) is None
    assert ob.taken_back(s, 25_000.0, "CE", D1, 1_000, upto=D1) is None


def test_half_gone_only_counts_soon_after():
    days = [D1 + pd.offsets.BDay(i) for i in range(6)]
    s = _states({(days[0], 25_000.0, "CE"): 1_000, (days[5], 25_000.0, "CE"): -800}, days=days)
    assert ob.taken_back(s, 25_000.0, "CE", days[0], 1_000, within=3)["t"] is None
    assert ob.taken_back(s, 25_000.0, "CE", days[0], 1_000, within=5)["t"] == days[5]


# ── stage_record ────────────────────────────────────────────────────────────────────────
def test_stage_record_in_contracts():
    s = _states({(D3, 25_000.0, "CE"): 2_000, (D3, 24_900.0, "PE"): -500})
    yard = {"max": {"CE": dict(day=date(2026, 10, 7), expiry=date(2026, 10, 13), K=22_800.0,
                               d_oi=65_000.0, a=65_000.0),
                    "PE": dict(day=date(2026, 10, 7), expiry=date(2026, 10, 13), K=22_500.0,
                               d_oi=-65_000.0, a=65_000.0)}}
    r = ob.stage_record(s, _summary(), yard, 100, 65, D3)
    assert r["CE"]["record"] and r["CE"]["prev"]["a"] == pytest.approx(1_000)
    assert not r["PE"]["record"] and r["PE"]["now"]["d_oi"] == -500
    assert ob.stage_record(s, _summary(), {}, 100, 65, D3) == {}


# ── stage_yards on a throw-away database ────────────────────────────────────────────────
@pytest.fixture
def stage_db(temp_db):
    """Five monthly NIFTY expiries, three sessions each (2, 1, 0 left), 17+ strikes around
    25,000. |OI change| = 1,000 x (left + 1) shares everywhere, one 99,999 cell at 1 left."""
    from src.data.repository import upsert_fno_bhavcopy, upsert_index_data
    exps = [date(2026, m, 24) for m in (5, 6, 7, 8, 9)]
    exps = [e if e.weekday() < 5 else e - timedelta(days=e.weekday() - 4) for e in exps]
    f, i = [], []
    for e in exps:
        days = [(pd.Timestamp(e) - pd.offsets.BDay(x)).date() for x in (2, 1, 0)]
        for left, d in zip((2, 1, 0), days):
            i.append(dict(trade_date=d, index_name="Nifty 50", open_val=25_000.0, high_val=25_020.0,
                          low_val=24_980.0, close_val=25_000.0, prev_close=25_000.0, points_chg=0.0,
                          pct_chg=0.0, volume=0, turnover_cr=0.0, pe_ratio=0.0, pb_ratio=0.0, div_yield=0.0))
            for k in range(23_000, 27_001, 100):
                for sd in ("CE", "PE"):
                    ch = 1_000.0 * (left + 1)
                    if left == 1 and e == exps[2] and k == 25_200 and sd == "CE":
                        ch = -99_999.0
                    f.append(dict(trade_date=d, instrument="OPTIDX", symbol="NIFTY", expiry_date=e,
                                  strike_price=float(k), option_type=sd, open_price=5.0, high_price=5.0,
                                  low_price=5.0, close_price=5.0, settle_price=5.0, contracts=10,
                                  value_lacs=1.0, open_interest=50_000.0, chg_in_oi=ch))
    upsert_index_data(pd.DataFrame(i))
    for d in sorted({r["trade_date"] for r in f}):
        upsert_fno_bhavcopy(pd.DataFrame([r for r in f if r["trade_date"] == d]))
    return exps


def test_stage_yards_one_query_for_every_stage(stage_db):
    day = stage_db[-1] + timedelta(days=7)
    y = ob.stage_yards("NIFTY", "OPTIDX", day, "monthly", [0, 1, 2, 7], 100)
    assert sorted(y) == [0, 1, 2]                                # no data 7 sessions out
    assert y[0]["n"] == 5 and y[0]["CE"] == pytest.approx(1_000)
    assert y[2]["PE"] == pytest.approx(3_000)
    m = y[1]["max"]["CE"]
    assert (m["K"], m["d_oi"], m["a"], m["expiry"]) == (25_200.0, -99_999.0, 99_999.0, stage_db[2])
    assert y[1]["max"]["PE"]["a"] == pytest.approx(2_000)
    past = ob._past_expiries("NIFTY", "OPTIDX", day)
    assert ob._yardstick("NIFTY", "OPTIDX", day, "monthly", 1, 100, past) == y[1]


def test_stage_yards_is_point_in_time_and_needs_four_expiries(stage_db):
    # on the 4th expiry's last day only 3 expiries are over: no yardstick
    assert ob.stage_yards("NIFTY", "OPTIDX", stage_db[3], "monthly", [0, 1], 100) == {}
    y = ob.stage_yards("NIFTY", "OPTIDX", stage_db[4], "monthly", [0], 100)
    assert y[0]["n"] == 4 and max(y[0]["expiries"]) == stage_db[3]
    assert ob.stage_yards("NIFTY", "OPTIDX", stage_db[-1] + timedelta(days=7), "weekly", [0], 100) == {}
    assert ob.stage_yards("NIFTY", "OPTIDX", stage_db[-1] + timedelta(days=7), "monthly", [], 100) == {}


# ── the 🏆 box's "Today's read": what today's biggest call and put moves say together ──
def _now(K, d_oi, state, lean):
    return {"now": dict(K=K, d_oi=d_oi, a=abs(d_oi), state=state, lean=lean)}


_Y = {"CE": 1_000 * 75, "PE": 1_000 * 75}          # the usual big move: 1,000 contracts at lot 75


def _read(ce, pe, y=_Y):
    from src.dashboard.views.options_analysis import _today_read
    return _today_read({"CE": ce, "PE": pe}, y, 75, 100)


def test_writers_on_both_sides_read_as_a_range_between_their_strikes():
    t = _read(_now(26_000, 2_000, "Short build-up", -1), _now(25_500, 1_500, "Short build-up", 1))
    assert "RANGE" in t and "capping at 26,000" in t and "flooring at 25,500" in t


def test_a_side_twice_the_other_sets_the_read():
    t = _read(_now(26_000, 3_000, "Short build-up", -1), _now(25_500, 1_200, "Short build-up", 1))
    assert "BEARISH" in t and "2.5×" in t


def test_both_sides_agreeing_and_a_weak_read_is_marked():
    t = _read(_now(26_000, 400, "Short covering", 1), _now(25_500, 600, "Short build-up", 1))
    assert "BULLISH" in t and "both sides agree" in t and "weak read" in t


def test_no_lean_on_either_side_cannot_tell():
    t = _read(_now(26_000, 3_000, "Unclear", 0), _now(25_500, 2_000, "Unclear", 0))
    assert "CAN'T TELL" in t


def test_buyers_on_both_sides_is_a_move_without_a_direction():
    t = _read(_now(26_000, 1_500, "Long build-up", 1), _now(25_500, 1_400, "Long build-up", -1))
    assert "EITHER WAY" in t
