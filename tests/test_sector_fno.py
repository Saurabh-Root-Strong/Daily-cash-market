"""Sector Performance's near / next futures | options blocks (src/analytics/sector_fno.py and the view)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import sector_fno as sf
from src.dashboard.views import sector_stance_board as sb

DAYS = pd.bdate_range("2025-06-02", periods=330)
DAY = DAYS[-1]


def _panel(drift: dict, last=None) -> pd.DataFrame:
    """Month rows for {symbol: daily drift that switches on for the last 21 sessions}."""
    rng, out = np.random.default_rng(1), []
    for s, d in drift.items():
        r = rng.normal(0, 0.004, len(DAYS))
        r[-21:] += d
        for slot in ("near", "next"):
            x = pd.DataFrame(dict(symbol=s, slot=slot, trade_date=DAYS, ret1=r, oi_dir=0.0, turn=1.0,
                                  expiry=pd.Timestamp("2026-12-29"), stance="long" if d > 0 else "short"))
            out.append(x[x["trade_date"] <= (last or {}).get((s, slot), DAY)])
    return pd.concat(out, ignore_index=True)


def test_basket_takes_the_rows_own_fno_stocks_and_weights():
    p = _panel({"A": .01, "B": .01, "C": -.01})
    got = sf.board(p, DAY, {"up": {"A": .6, "B": .3, "CASH": .1}, "heavy": {"A": .1, "C": .9}, "light": {"A": .9, "C": .1}})
    assert got["up"]["members"] == {"A": .6, "B": .3}            # a stock without futures is not in the basket
    assert (got["up"]["near"], got["up"]["next"]) == ("long", "long")
    assert (got["heavy"]["near"], got["light"]["near"]) == ("short", "long")


def test_one_stock_is_not_its_sector_and_is_flagged_single_only_when_alone():
    got = sf.board(_panel({"A": .01}), DAY, {"many": {"A": .5, "X": .5}, "alone": {"A": 1.0}, "none": {"X": 1.0}})
    assert got["many"]["near"] is None and not got["many"]["single"]
    assert got["alone"]["single"] and not got["none"]["single"]


def test_a_month_missing_that_day_is_not_read_from_an_older_session():
    p = _panel({"A": .01, "B": .01}, last={("B", "next"): DAYS[-2]})
    got = sf.board(p, DAY, {"s": {"A": .5, "B": .5}})["s"]
    assert got["near"] == "long" and got["next"] is None
    assert sf.board(p, DAY + pd.Timedelta(days=1), {"s": {"A": 1.0}}) == {}


def test_groups_leave_out_stocks_that_do_not_count_that_day():
    s = pd.DataFrame(dict(trade_date=[DAY] * 3 + [DAYS[0]], symbol=list("ABCD"), sector="IT", sub=["x", "x", "y", "x"],
                          w=[.7, 0, .3, 1], w_sub=[1, 0, 1, 1], r=.01, w0=5.0))
    assert sf.groups(s, DAY) == {"IT": {"A": .7, "C": .3}}
    assert sf.groups(s, DAY, "sub") == {("IT", "x"): {"A": 1.0}, ("IT", "y"): {"C": 1.0}}


def test_a_stock_unreadable_for_one_day_keeps_its_weight_but_an_illiquid_one_does_not():
    s = pd.DataFrame(dict(trade_date=[DAYS[-2]] * 3 + [DAY] * 3, symbol=list("ABC") * 2, sector="IT", sub="x",
                          w=[.5, .3, .2, .6, 0, 0], w_sub=[.5, .3, .2, .6, 0, 0], r=[.01] * 4 + [np.nan, .01], w0=5.0))
    assert sf.groups(s, DAY) == {"IT": {"A": .6, "B": .3}}


def _cash(drift: dict) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(dict(symbol=s, trade_date=DAYS, r=np.r_[np.random.default_rng(3).normal(0, .004, len(DAYS) - 21),
                                                                   np.full(21, d)])) for s, d in drift.items()], ignore_index=True)


def test_sessions_before_fno_take_the_cash_return_and_futures_are_never_replaced():
    p = _panel({"A": .01, "B": .01})
    p = p[p["trade_date"] >= DAYS[-30]]                            # both joined F&O 30 sessions ago
    g = {"s": {"A": .5, "B": .5}}
    assert sf.board(p, DAY, g)["s"]["near"] == "no data"
    assert sf.board(p, DAY, g, _cash({"A": -.01, "B": -.01}))["s"]["near"] == "long"      # cash falls, futures rule
    full = sf.xs.with_cash(sf._filed(p, None), _cash({"A": 0., "B": 0.}))
    assert not full.duplicated(["symbol", "slot", "trade_date"]).any() and len(full) == 2 * 2 * len(DAYS)


def test_futures_under_an_old_name_join_the_company_on_the_page():
    p = _panel({"OLD": .01, "B": .01})
    got = sf.board(p, DAY, {"s": {"NEW": .5, "B": .5}}, names={"OLD": "NEW"})["s"]
    assert set(got["members"]) == {"NEW", "B"} and got["near"] == "long"
    assert dict(sf.month_rows(p, DAY, {"OLD": "NEW"})[["symbol", "fut"]].values)["NEW"] == "OLD"


def test_name_chains():
    from src.analytics.sector_stance import _chain
    c = _chain([("LTI", "LTIM"), ("LTIM", "LTM")], [("ICICIPRULI", "ICICILIFE"), ("MAHSCOOTER", "BAJAJNIV"), ("LTI", "WRONG")],
               {"LTM", "ICICILIFE", "MAHSCOOTER"})
    assert c == {"LTI": "LTM", "LTIM": "LTM", "ICICIPRULI": "ICICILIFE", "BAJAJNIV": "MAHSCOOTER"}


@pytest.fixture
def view(monkeypatch):
    e = pd.Timestamp("2026-12-29")
    f = {"sector": {"IT": {"members": {"A": .8, "B": .2}, "single": False, "near": "long", "next": "flat"}},
         "sub": {("IT", "one"): {"members": {"A": 1.0}, "single": True, "near": None, "next": None},
                 ("IT", "part"): {"members": {"B": .4}, "single": False, "near": None, "next": None}},
         "stock": {("A", "near"): ("long", e), ("B", "near"): ("short", e), ("A", "next"): ("flat", e), ("B", "next"): ("flat", e)},
         "exp": {"near": e, "next": e}, "fut": {"A": "A", "B": "B"}}
    pos = {("A", e.date()): dict(stance="bearish", flow5=-.5), ("B", e.date()): dict(stance="bullish", flow5=.9),
           "_day": date(2026, 12, 22)}
    monkeypatch.setattr(sb, "_fno", lambda d: f)
    monkeypatch.setattr(sb, "_fno_pos", lambda d, x: pos)
    return f


def test_tags_per_level(view):
    d = date(2026, 12, 22)
    near = lambda t, lv, **k: list(sb._with_fno(t, lv, d, **k)["_fnear"])                    # noqa: E731
    assert near(pd.DataFrame({"sector": ["IT", "Textiles"]}), "sector") == [
        ["F▲ LONG", "SEP", "O▼ SHORT"], ["F—", "SEP", "O—"]]                 # -.5 x .8 + .9 x .2 = -.22: weighted
    assert near(pd.DataFrame({"sector": ["IT"]}), "sector", wait=False) == [["F▲ LONG", "SEP", "O…"]]
    assert near(pd.DataFrame({"sector": ["k1", "k2"], "name": ["one", "part"]}), "sub", sector="IT") == [
        ["F▲ LONG", "SEP", "O▼ SHORT"], ["F—", "SEP", "O—"]]
    assert near(pd.DataFrame({"sector": ["B", "CASH"]}), "stock") == [
        ["F▼ SHORT", "SEP", "O▲ LONG"], ["F— no futures", "SEP", "O—"]]


def test_no_fno_that_day_leaves_the_table_as_it_was(monkeypatch):
    monkeypatch.setattr(sb, "_fno", lambda d: {})
    t = pd.DataFrame({"sector": ["IT"]})
    assert list(sb._with_fno(t, "sector", date(2019, 9, 3))) == ["sector"]
    assert "2022" in sb._fno_note(date(2019, 9, 3), t)[0] and "not in yet" in sb._fno_note(date(2026, 12, 23), t)[0]


def test_notes_name_thin_unread_and_too_new_sectors(view):
    view["sector"]["Realty"] = {"members": dict.fromkeys("CDEF", .25), "single": False, "near": "no data", "next": "no data"}
    note = " / ".join(sb._fno_note(date(2025, 6, 16), pd.DataFrame({"sector": ["IT", "Realty", "Textiles"]})))
    assert "2-3 stocks: IT (2)" in note and "to read: Textiles (0)" in note and "history: Realty" in note


def test_pressure_sits_on_a_long_or_short_basket_only_and_is_the_fno_tabs_number():
    p, model = _panel({"A": .01, "B": .01, "C": 0., "D": 0.}), np.array([.2, .5, .3, .1])
    g = {"up": {"A": .6, "B": .4}, "one": {"A": .5, "X": .5}}
    got = sf.board(p, DAY, g, model=model)
    whole = sf.xs.bucket_series(p, ("A", "B"), "near", "b", g["up"])       # the tab reads the whole record
    assert got["up"]["near_press"] == pytest.approx(sf.xs._press(whole, model)) and 0 < got["up"]["near_press"] < 1
    assert np.isnan(got["one"]["near_press"]) and np.isnan(sf.board(p, DAY, g)["up"]["near_press"])
    flat = whole.assign(stance="flat")
    assert np.isnan(sf.xs._press(flat, model))


def test_pressure_is_the_last_tag_and_absent_when_unread(view):
    d = date(2026, 12, 22)
    view["sector"]["IT"].update(near_press=.724, next_press=float("nan"))
    view["press"] = {("A", "near"): .6}
    t = sb._with_fno(pd.DataFrame({"sector": ["IT"]}), "sector", d)
    assert t["_fnear"][0] == ["F▲ LONG", "SEP", "O▼ SHORT", "P72%"] and t["_fnext"][0][-1][0] == "O"
    s = sb._with_fno(pd.DataFrame({"sector": ["A", "B"]}), "stock", d)
    assert s["_fnear"][0][-1] == "P60%" and len(s["_fnear"][1]) == 3
    one = sb._with_fno(pd.DataFrame({"sector": ["k"], "name": ["one"]}), "sub", d, sector="IT")
    assert one["_fnear"][0][-1] == "P60%"


def test_a_sector_whose_futures_oppose_master_stance_is_named_with_its_cover(view):
    assert sf.covered({"D": {"A": .4, "B": .2, "X": .4}, "E": {}}, ["A", "B", "Z"]) == {"D": pytest.approx(.6)}
    view["cover"], t = {"IT": .63}, lambda s: pd.DataFrame({"sector": ["IT", "Textiles"], "stance": [s, "long"]})
    hit = " / ".join(sb._fno_note(date(2025, 6, 16), t("short")))
    assert "opposite of Master stance" in hit and "IT (futures cover 63% of its weight)" in hit and "Textiles (futures" not in hit
    for s in ("long", "flat"):
        assert "opposite" not in " / ".join(sb._fno_note(date(2025, 6, 16), t(s)))
    del view["cover"]                                                     # a result kept from before this figure existed
    assert "opposite" not in " / ".join(sb._fno_note(date(2025, 6, 16), t("short")))
