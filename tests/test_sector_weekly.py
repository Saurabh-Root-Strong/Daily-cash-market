"""Sector Performance's Weeks box: past rows are the page's own rows, nothing later leaks in, the two boxes behave."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import cash_lean as cl
from src.analytics import delivery_stance as ds
from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst
from src.analytics import sector_weekly as sw
from src.dashboard.views import index_performance as ip
from src.dashboard.views import sector_stance_board as board
from src.dashboard.views import sector_weekly_table as wt

DAYS = pd.bdate_range("2024-01-01", periods=420)
SECT = {"A": ("Steel", "Pipes"), "B": ("Steel", "Pipes"), "C": ("Steel", "Rods"), "D": ("Banks", "Banks"), "E": ("Banks", "Banks")}


def _stocks(cut=None, shift=0.0):
    rng, out = np.random.default_rng(3), []
    for s, (sec, sub) in SECT.items():
        x = pd.DataFrame({"symbol": s, "sector": sec, "sub": sub, "trade_date": DAYS, "i": range(len(DAYS)),
                          "r": rng.normal(0, .015, len(DAYS)), "turn": rng.uniform(20, 40, len(DAYS)),
                          "deliv_per": rng.uniform(30, 60, len(DAYS)), "w0": 30.0, "vote": True})
        if cut is not None:
            x.loc[x["trade_date"] > cut, "r"] += shift
        x["mom21"] = x["r"].rolling(21, min_periods=15).sum()
        out.append(x)
    s = pd.concat(out, ignore_index=True)
    s["w"] = 1 / s.groupby(["sector", "i"])["symbol"].transform("size")
    s["w_sub"] = 1 / s.groupby(["sector", "sub", "i"])["symbol"].transform("size")
    return s


def _futures(s):
    p = []
    for slot, exp in (("near", "2025-08-28"), ("next", "2025-09-30")):
        p.append(s[["symbol", "trade_date"]].assign(slot=slot, expiry=pd.Timestamp(exp), ret1=s["r"], oi_dir=1.0, turn=1.0,
                                                    left=5, stance="long", inst="FUTSTK"))
    p.append(p[0].assign(slot="all", settle=False))
    return pd.concat(p, ignore_index=True)


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(sst, "_bench", lambda a, b: pd.Series(100.0, index=DAYS))
    monkeypatch.setattr(sw.iw, "no_session", lambda *a: {"closed": [], "to_come": []})
    monkeypatch.setattr(sw.pw, "_week_open", lambda *a: False)

    def make(**k):
        s = _stocks(**k)
        p = sst.build_panel(s)
        return s, p, sst.build_panel(s, "sub", p)
    return make


def _read(s, p, sp, days, sector, sub=""):
    a = sp if sub else p
    lean = cl.frame(a.pivot(index="trade_date", columns="sector", values="ret1"))
    fits = {d: dict.fromkeys(("stance", "lean", "dlv", "fut")) for d in days}
    fits = {d: f | {"stance": np.array([0.3, 0.5, 0.1])} for d, f in fits.items()}
    own = s[(s["sector"] == sector) & ((s["sub"] == sub) | (sub == ""))]
    dlv = ds.frames(s)["sub" if sub else "sector"]
    out = sw.readings(a[a["sector"] == sw.key_of(sector, sub)], own, lean, dlv, days, fits, sector, sub)
    fno = sw.futures(_futures(s), own, {}, days, fits, sector, sub)
    return {d: out[d] | {"fno": fno[d]} for d in days}


@pytest.mark.parametrize("sector,sub", [("Steel", ""), ("Steel", "Pipes"), ("Steel", "Rods")])
def test_a_past_row_is_the_boards_row(data, sector, sub):
    s, p, sp = data()
    d = DAYS[-30].date()
    got = _read(s, p, sp, [d], sector, sub)[d]
    b = sst.board(sp if sub else p, s, d, np.array([0.3, 0.5, 0.1]), level="sub" if sub else "sector",
                  parent=sector if sub else None, min_n=3 if sub else 5)
    want = b[b["sector"] == sw.key_of(sector, sub)]
    lv = "sub" if sub else "sector"
    assert board._cells(next(pd.DataFrame([got["row"]]).itertuples()), lv) == board._cells(next(want.itertuples()), lv)
    f = _futures(s)
    want = sf.board(f, d, sf.groups(s, d, lv), s, {})[(sector, sub) if sub else sector]
    assert str(got["fno"][lv][(sector, sub) if sub else sector]) == str(want)


def test_nothing_after_the_day_changes_it(data):
    d = DAYS[-30]
    for sub in ("", "Pipes"):
        a, b = (_read(*data(cut=d, shift=x), [d.date()], "Steel", sub) for x in (0.0, 0.05))
        assert str(a) == str(b)


def test_many_days_at_once_equal_one_by_one(data):
    s, p, sp = data()
    days = [x.date() for x in DAYS[[-60, -31, -30, -1]]]
    many = _read(s, p, sp, days, "Steel")
    assert all(str(many[d]) == str(_read(s, p, sp, [d], "Steel")[d]) for d in days)
    m = sst.pressure_models(p, days, 1)
    assert all(str(m[d]) == str(sst.pressure_model(p, d, 1)) for d in days)


def test_weeks_compound_the_days_and_stop_at_the_day(data):
    s, p, _ = data()
    day = DAYS[-30].date()
    own = p[p["sector"] == "Steel"]
    rows, ret = sw.weeks(own, day, 12, {DAYS[-31].date()})
    assert len(rows) == 12 and rows[0]["end"] == day and max(ret) == day
    r = own.set_index("trade_date")["ret1"]
    k = rows[1]
    assert np.isclose(k["ret"], np.prod([1 + r[pd.Timestamp(d)] for d in k["days"]]) - 1) and len(k["days"]) == 5
    assert [k["expiry"] for k in rows].count(True) == 1


def _weeks(monkeypatch, days, day, n=12, held=None):
    """sw.weeks on the real calendar rules, with `held` as the sessions known to have been held."""
    from src.analytics import options_board as ob
    monkeypatch.setattr(ob, "_session_days", lambda: [x.date() for x in (days if held is None else held)])
    monkeypatch.setattr(ob, "_holidays", lambda: {date(2026, 11, 24)})
    p = pd.DataFrame({"trade_date": days, "ret1": 0.01})
    return sw.weeks(p, day, n)[0]


def test_weeks_run_expiry_to_expiry_across_the_change_of_expiry_day(monkeypatch):
    days = pd.bdate_range("2025-07-01", "2025-10-31")
    w = _weeks(monkeypatch, days, date(2025, 9, 12), 4)
    assert [(k["from"], k["to"]) for k in w] == [
        (date(2025, 9, 10), date(2025, 9, 16)), (date(2025, 9, 3), date(2025, 9, 9)),
        (date(2025, 8, 29), date(2025, 9, 2)), (date(2025, 8, 22), date(2025, 8, 28))]
    assert [len(k["days"]) for k in w] == [3, 5, 3, 5]                     # the week of the change is short
    assert w[0]["open"] and w[0]["to_come"] == [date(2025, 9, 15), date(2025, 9, 16)] and not any(k["open"] for k in w[1:])


def test_a_holiday_on_expiry_tuesday_ends_the_week_on_monday(monkeypatch):
    days = pd.bdate_range("2026-10-01", "2026-11-23")                      # Tue 24 Nov 2026 is a holiday, nothing held after
    k = _weeks(monkeypatch, days, date(2026, 11, 23))[0]
    assert k["end"] == date(2026, 11, 23) and not k["open"] and k["closed"] == [date(2026, 11, 24)] and k["to_come"] == []


def test_a_weekend_session_stays_in_its_expiry_week(monkeypatch):
    days = pd.bdate_range("2026-01-01", "2026-03-31").union(pd.DatetimeIndex(["2026-02-01"]))      # Sunday, budget day
    k = next(k for k in _weeks(monkeypatch, days, date(2026, 2, 27)) if date(2026, 2, 1) in k["days"])
    assert (k["from"], k["to"]) == (date(2026, 1, 28), date(2026, 2, 3)) and len(k["days"]) == 6


def test_no_session_is_lost_or_counted_twice_and_the_oldest_week_is_whole(monkeypatch):
    days = pd.bdate_range("2024-01-01", "2026-10-30")
    for day in (d.date() for d in days[-330::13]):
        for n in (1, 12, 52):
            w = _weeks(monkeypatch, days, day, n)
            got = [d for k in w[::-1] for d in k["days"]]
            a = w[-1]["from"]
            assert len(w) == n and got == [x.date() for x in days if a <= x.date() <= day]


def test_days_without_fno_or_reading_show_dashes(data):
    s, _, _ = data()
    d = DAYS[-30].date()
    own = s[s["sector"] == "Steel"]
    fits = {d: {"fut": None}}
    assert sw.futures(_futures(s), own, {}, [d], fits, "Steel", latest=DAYS[-40].date()) == {d: {}}      # F&O file not in yet
    assert sw.futures(None, own, {}, [d], fits, "Steel") == {d: {}}
    src = wt.Sector("Steel", "", d, d, "sp")
    r = src.rows(["w"], "Week", [None], {}, [d], None).iloc[0]
    assert r[board.NEAR] == ["F—", "SEP", "O—"] and r["Master stance"] == ["F—"] and r[board.HP] == "—" and np.isnan(r[wt.MOVE])
    assert "F&O record starts" in src.notes({}, [{"end": date(2021, 5, 7)}])[0]
    assert "is not in" in src.notes({}, [{"end": date(2026, 12, 24)}])[0]


def test_flags_only_in_the_days_table():
    for sub in ("", "Pipes"):
        src = wt.Sector("Steel", sub, DAYS[-1].date(), DAYS[-1].date(), "sp")
        assert wt.FLAGS in src.helps("Day") and wt.FLAGS not in src.helps("Week")
        assert "{}" not in src.helps("Week")["Week"] and src.tagged(ip.ND) and not src.tagged("Master stance")


def test_blocks_are_fixed_so_a_longer_range_reuses_them():
    d = tuple(x.date() for x in DAYS[::-5])
    a, b = wt._blocks(d[:20]), wt._blocks(d)
    assert sum(b, ()) == d and set(a[:-1]) <= set(b)


def test_two_boxes_one_row_at_a_time(monkeypatch):
    st = {board._FIND: "TCS"}
    monkeypatch.setattr(board.st, "session_state", st)
    names, S = ["IT", "Realty"], board._SEL
    tick = lambda row, box, on, first=0: (st.update(k={"edited_rows": {row: {board._BOX + box: on}}}),          # noqa: E731
                                          board._ticks(S, names, "sector", None, first, "k"))
    opened = lambda: board._opened(S, names, "sector")                                                          # noqa: E731
    tick(0, "Weeks", True)
    assert opened() == ("IT", ("Weeks",)) and st[board._FIND] is None                # the stock search closes
    tick(0, "Subsectors", True)
    assert opened() == ("IT", ("Subsectors", "Weeks"))
    n = st[f"{S}_n"]
    tick(0, "Weeks", True, first=1)                                                   # the piece under the open row
    assert opened() == ("Realty", ("Weeks",)) and st[f"{S}_n"] == n + 1
    board._show(S, ["Realty"], "sector", None, "Realty", "Weeks", False)
    assert opened() == (None, ())
    st[board._SUB] = ("IT", "Software")                                              # the stock search opens the stocks
    assert board._opened(board._SUB, ["Software"], "sub", "IT") == ("Software", ("Stocks",))
    assert board._opened(board._SUB, ["Software"], "sub", "Realty") == (None, ())    # another sector's


def test_helpers_other_pages_borrow_from_the_view_modules_exist():
    """The weekly tables call each other's helpers when drawn, so a removed one only fails on the page."""
    import ast
    import importlib
    from pathlib import Path
    folder, bad = Path(board.__file__).parent, []
    for f in folder.glob("*.py"):
        tree, alias = ast.parse(f.read_text(encoding="utf-8")), {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "src.dashboard.views":
                alias |= {a.asname or a.name: a.name for a in n.names}
        used = {(alias[n.value.id], n.attr) for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias}
        bad += [(f.name, m, x) for m, x in sorted(used) if not hasattr(importlib.import_module(f"src.dashboard.views.{m}"), x)]
    assert not bad
