"""Index Performance: a bucket's week-by-week and day-by-day rows are the page's own row on those dates."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import bucket_weekly as bw
from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.dashboard.views import bucket_weekly_table as bt
from src.dashboard.views import index_performance as ip


@pytest.fixture(scope="module")
def data():
    try:
        p, c = fs.get_panel(), fs.get_cash()
    except Exception:                                                  # noqa: BLE001
        p, c = pd.DataFrame(), None
    if p.empty:
        pytest.skip("no futures panel")
    return p, c


@pytest.mark.parametrize("day, sym, split", [(date(2026, 10, 15), "NIFTY", "size"), (date(2026, 12, 18), "BANKNIFTY", "owner")])
def test_a_week_row_is_the_page_row_of_its_last_day(data, day, sym, split):
    """15 Oct 2026: the weeks before 30 Sep must use the members of that time."""
    p, c = data
    d = bw.sessions(p, day)[4][-1]
    model = fs.pressure_model(p, d)[0]
    ref = xs.bucket_board(p, d, model, sym, split, cash=c).set_index(["bucket", "slot"])
    for b in xs.basket(day, sym, split)["buckets"]:
        v = bw.readings(p, c, [d], sym, b, split)[d]
        assert v["members"] == tuple(xs.basket(d, sym, split)["buckets"][b])
        for s in xs.SLOTS:
            for k, x in v[s].items():
                y = ref.loc[(b, s), k]
                assert x == y or (pd.isna(x) and pd.isna(y)), (b, s, k)


def test_nothing_after_the_day_changes_it(data):
    p, c = data
    d = date(2026, 11, 20)
    cut, ccut = p[p["trade_date"] <= pd.Timestamp(d)], c[c["trade_date"] <= pd.Timestamp(d)]
    a, b = (bw.get_bucket_weekly(d, "NIFTY", "Top 10", "size", x, y, 3) for x, y in ((p, c), (cut, ccut)))
    assert [k["end"] for k in a["weeks"]] == [k["end"] for k in b["weeks"]] and a["ret"] == b["ret"]
    assert all(a["read"][k][s]["stance"] == b["read"][k][s]["stance"] and
               np.isclose(a["read"][k][s]["z"], b["read"][k][s]["z"]) for k in a["read"] for s in xs.SLOTS)


def test_weeks_and_moves(data):
    p, c = data
    v = bw.get_bucket_weekly(date(2026, 12, 24), "NIFTY", "Top 10", "size", p, c)
    w = {k["end"]: k for k in v["weeks"]}
    assert len(w) == bw.SHOW_WEEKS == 12 and v["weeks"][0]["open"]
    assert v["weeks"][0]["days"] == [date(2026, 12, 23), date(2026, 12, 24)] and v["weeks"][0]["closed"] == [date(2026, 12, 25)]
    assert v["weeks"][0]["to_come"] == [date(2026, 12, 28), date(2026, 12, 29)]
    assert date(2026, 11, 8) in w[date(2026, 11, 9)]["days"]                                  # a Sunday session
    assert w[date(2026, 11, 23)]["expiry"] and not w[date(2026, 12, 22)]["expiry"]              # Tuesday 24 Nov was a holiday
    mem = xs.basket(date(2026, 12, 24))["buckets"]["Top 10"]
    s = xs.bucket_series(p[p["symbol"].isin(mem)], mem, "near").set_index("trade_date")["ret1"]
    for k in v["weeks"]:
        x = s[(s.index >= pd.Timestamp(k["days"][0])) & (s.index <= pd.Timestamp(k["end"]))]
        assert np.isclose(k["ret"], (1 + x).prod() - 1)
    mid = bw.get_bucket_weekly(date(2026, 12, 16), "NIFTY", "Top 10", "size", p, c, 1)["weeks"][0]
    assert mid["open"] and mid["days"] == [date(2026, 12, 16)]
    assert mid["to_come"] == [date(2026, 12, d) for d in (17, 18, 21, 22)]


def test_total_and_a_bucket_that_did_not_exist():
    assert bw.total([None, np.nan]) is None and np.isclose(bw.total([0.1, np.nan, 0.1]), 0.21)
    assert bw.basket_on(date(2026, 12, 24), "NIFTY", "Private banks") == ((), None)
    assert bw.kind("Top 4") == bw.kind("Top 10")


def test_cells_wait_for_options_and_survive_no_reading():
    d, e = date(2026, 12, 21), date(2026, 12, 29)
    row = {"stance": "short", "sessions": 3, "flip": pd.Timestamp(2026, 12, 17), "pressure": .7, "press_word": "holding",
           "since": -.01, "worked": .01, "censored": False, "n_long": 0, "n_short": 2, "n_flat": 0, "n_none": 0, "members": 2,
           "expiry": pd.Timestamp(e)}
    read = {d: {"members": ("A", "B"), "weights": None, "near": row, "next": {}}}
    c = bt.cells(read, [d, date(2026, 12, 22)], "Top 2", None, None)
    assert c["Near futures | options"][0] == ["F▼ SHORT", "SEP", "O…"] and c["Near held for | pressure"][0].endswith("| 70%")
    assert c["Next futures | options"][0][0] == "F—" and c["Near futures | options"][1][0] == "F—"
    pos = {d: {"_day": d, **{(s, e): {"flow5": .4, "stance": "bullish"} for s in "AB"}}}
    c = bt.cells(read, [d], "Top 2", pos, {d: {"word": "long", "press": .5}})
    assert c["Near futures | options"][0][2] == "O▲ LONG" and c[ip.DLV][0] == ["F▲ LONG", "P50%"]
    assert set(bt.helps("Week")) - {"Week", bt.MOVE} <= set(c.columns)


def test_turns_and_basket_notes():
    ds = [date(2026, 12, k) for k in (21, 22, 23, 24)]
    r = {d: {"near": {"stance": s}, "members": m} for d, s, m in zip(ds, ("flat", "flat", "flat", "short"), ("A", "A", "A", "B"))}
    assert bt.turns(r, ds).endswith("■ FLAT Mon 21 – Wed 23 Dec → ▼ SHORT Thu 24 Dec.")
    assert "all 3 days that could be read" in bt.turns(r, [*ds[:3], date(2026, 12, 25)])
    assert "on every day" in bt.turns(r, ds[:3]) and bt.turns({}, ds) == ""
    assert "since joined: B; since left: A" in bt.basket_notes(r, [{"end": ds[3]}, {"end": ds[0]}])[0]
    assert bt.basket_notes(r, [{"end": ds[1]}, {"end": ds[0]}]) == []


def test_two_boxes_one_bucket_at_a_time(monkeypatch):
    names, s = ["Top 10", "Next 10"], {}
    monkeypatch.setattr(ip.st, "session_state", s)
    ip._show("k", names, "Top 10", "Weeks", True)
    assert ip._opened("k", names) == ("Top 10", ("Weeks",))
    s["w"] = {"edited_rows": {0: {"Stocks": True}}}
    ip._ticks("k", names, 0, "w")
    assert ip._opened("k", names) == ("Top 10", ("Stocks", "Weeks"))                   # both boxes under one bucket
    ip._show("k", names, "Top 10", "Stocks", False)
    assert ip._opened("k", names) == ("Top 10", ("Weeks",))
    s["w"] = {"edited_rows": {"0": {"Weeks": True}}}
    ip._ticks("k", names, 1, "w")                                                    # the piece under the open row
    assert ip._opened("k", names) == ("Next 10", ("Weeks",)) and s["k_n"] == 4
    ip._show("k", names, "Next 10", "Weeks", False)
    assert ip._opened("k", names) == (None, ())
    s["k"] = "Top 10"                                                                # state from before the second box
    assert ip._opened("k", names) == ("Top 10", ("Stocks",)) and ip._opened("k", ["Other"]) == (None, ())


def test_known_starts_at_the_week_of_the_date_and_drops_unread_weeks():
    ends = [date(2022, 7, 14), date(2022, 7, 7), date(2022, 6, 30)]
    v = {"weeks": [bw.iw.bounds(d) | {"end": d} for d in ends], "read": {ends[0]: {"near": {"stance": "flat"}}, ends[1]: {"near": {"stance": "long"}},
                                                       ends[2]: {"near": {"stance": "no data"}}}}
    assert [k["end"] for k in bt.known(v, date(2022, 7, 6))["weeks"]] == ends[:2]                  # a Wednesday: its week
    assert [k["end"] for k in bt.known(v, date(2022, 6, 1))["weeks"]] == ends[:2] and len(v["weeks"]) == 3


def test_old_weeks_say_their_members_are_a_later_list():
    r = {d: {"members": ("A",)} for d in (date(2026, 12, 24), date(2025, 1, 3))}
    note = bt.basket_notes(r, [{"end": d} for d in r])
    assert len(note) == 1 and "up to 03 Jan 2025" in note[0]
    r = {date(2026, 12, 24): {"members": ("A",)}, date(2026, 9, 18): {"members": ("B",)}, date(2026, 3, 27): {"members": ("B",)}}
    note = bt.basket_notes(r, [{"end": d} for d in r])                       # both: a real change and the later list
    assert "18 Sep 2026" in note[0] and "since joined: A" in note[0] and "27 Mar 2026" in note[1]


def test_hover_texts_belong_to_the_table():
    assert "NSE's own weights" in str(bt.helps("Week", "S_IT")) or bt.helps("Week", "S_IT") != bt.helps("Week")
    assert bt.helps("Day", "BANKNIFTY", "owner")["Near held for | pressure"] == ip._OWN_HELP["Near held for | pressure"]


def test_long_range_without_counts_reads_the_same_words(data):
    from src.analytics import options_stance as osn
    p, _ = data
    d = date(2026, 12, 18)
    e = sorted({x.date() for x in p[(p["symbol"] == "SBIN") & (p["trade_date"] == pd.Timestamp(d)) & p["slot"].isin(xs.SLOTS)]["expiry"]})
    want = {d: {"SBIN": e, "PNB": e}, date(2026, 12, 11): {"SBIN": e}}
    a, b = osn.positions_days(want), osn.positions_days(want, counts=False)
    assert a and {k: v.keys() for k, v in a.items()} == {k: v.keys() for k, v in b.items()}
    assert all(a[k][c]["stance"] == b[k][c]["stance"] and a[k][c]["flow5"] == b[k][c]["flow5"] for k in a for c in a[k])


def test_price_move_is_a_number_so_it_sorts():
    c = pd.DataFrame({k: ["x"] * 4 for k in bt.helps("Week")})
    r = bt._rows(["a", "b", "c", "d"], "Week", [-0.0004, 0.0123, None, np.nan], c)[bt.MOVE]
    assert r.dtype == float and list(r[:2]) == [0.0, 1.2] and not np.signbit(r[0]) and r[2:].isna().all()
    assert ip._columns(bt.helps("Week"), c)[bt.MOVE]["type_config"]["type"] == "number"
