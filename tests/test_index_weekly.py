"""Index weeks: who is behind a move, option legs, stages, and words that match the numbers."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import index_weekly as iw
from src.dashboard.views import index_weekly_table as tab


def _data(weeks=120, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2023-12-29", periods=5 * weeks - 2)   # expiry weeks: Friday to Thursday until 28 Aug 2025, then a short one
    close = pd.Series(20000 * np.exp(np.cumsum(rng.normal(0, .008, len(d)))), index=d)
    fut = pd.DataFrame({"trade_date": d, "oi": 65e5 * np.exp(np.cumsum(rng.normal(0, .02, len(d)))),
                        "lf": 20 - np.arange(len(d)) % 21, "settle": np.arange(len(d)) % 21 == 20, "gone": 0.0})
    fl = pd.DataFrame(rng.normal(0, 1e6, (len(d), 4)), index=d, columns=list(iw.LEGS))
    fl["n"] = fl.abs().sum(axis=1)
    return fut, close, fl


def test_who_is_behind_the_week():
    fut, close, fl = _data()
    f = fut.set_index("trade_date")
    a, b = f.index[-6], f.index[-1]
    f["settle"] = False

    def last(move, oi):
        c, g = close.copy(), f.copy()
        c[b] = c[a] * (1 + move)
        g.loc[b, "oi"] = g.loc[a, "oi"] * (1 + oi)
        return iw.weekly(g.reset_index(), c, fl, 65).iloc[-1]
    assert [last(*x)["who"] for x in ((.05, .1), (.05, -.1), (-.05, .1), (-.05, -.1))] == \
        ["new longs", "shorts closing", "new shorts", "longs closing"]
    assert last(.05, -.006)["who"] == ""                       # 0.6% fewer positions is not 'shorts closing'
    assert last(.0001, .1)["side"] == "flat" and np.isnan(last(.05, .1)["oi_usual"])


def test_weeks_run_from_expiry_to_expiry():
    D = pd.to_datetime
    got = lambda *x: [f"{y:%Y-%m-%d}" for y in iw.week_to(D(list(x)))]                              # noqa: E731
    assert got("2026-12-23", "2026-12-29", "2026-12-30", "2027-01-05") == ["2026-12-29"] * 2 + ["2027-01-05"] * 2
    assert got("2024-01-05", "2024-01-11", "2024-01-12") == ["2024-01-11"] * 2 + ["2024-01-18"]       # Thursday expiries
    assert got("2025-08-28", "2025-08-29", "2025-09-02", "2025-09-03") == ["2025-08-28"] + ["2025-09-02"] * 2 + ["2025-09-09"]
    assert iw.bounds(date(2025, 9, 1)) == {"from": date(2025, 8, 29), "to": date(2025, 9, 2)}
    assert iw.bounds(date(2026, 11, 23)) == {"from": date(2026, 11, 18), "to": date(2026, 11, 24)}     # expiry pulled to Monday
    assert iw.pw._week_open(pd.Timestamp("2026-12-24"), date(2026, 12, 29))
    assert not iw.pw._week_open(pd.Timestamp("2026-11-23"), date(2026, 11, 24))                       # Tuesday was a holiday


def test_every_nifty_expiry_ends_its_week():
    from src.data.repository import query_dataframe
    try:
        e = query_dataframe("SELECT DISTINCT expiry_date e FROM fno_bhavcopy WHERE symbol = 'NIFTY' AND instrument = 'OPTIDX' "
                            "AND trade_date = expiry_date AND trade_date BETWEEN '2022-01-01' AND '2026-12-31'")
        s = query_dataframe("SELECT DISTINCT trade_date d FROM fno_bhavcopy WHERE symbol = 'NIFTY' AND instrument = 'FUTIDX' "
                            "AND trade_date BETWEEN '2022-01-01' AND '2026-12-31'")
    except Exception:                                                  # noqa: BLE001
        pytest.skip("no database")
    if not len(e):
        pytest.skip("no F&O on record")
    d = pd.DatetimeIndex(sorted(pd.to_datetime(s["d"])))
    ends = set(pd.Series(d, index=d).groupby(iw.week_to(d)).last())
    # 21 Oct 2025, Diwali: only the evening hour came after the expiry of the 20th
    assert set(pd.to_datetime(e["e"])) - ends == {pd.Timestamp("2025-10-20")}


def test_a_settled_contract_leaves_at_its_own_close():
    d = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30"])
    p = pd.DataFrame([(x, "NIFTY", "all", o) for x, o in zip(d, (100., 130., 95.))] + [(d[1], "NIFTY", "settled", 40.)],
                     columns=["trade_date", "symbol", "slot", "oi"])
    f = iw.all_months(p, "NIFTY")
    assert list(f["oi"]) == [100, 90, 95] and list(f["gone"]) == [0, 40, 0]
    assert len(iw.all_months(p, "NIFTY", date(2026, 12, 29))) == 2


def test_the_roll_itself_is_not_news():
    """Every settlement takes 30% of open interest away, and it comes back after: only what differs from that is read."""
    fut, close, fl = _data()
    n = np.arange(len(fut))
    fut["oi"] = 65e5 * np.where(n % 21 == 20, .7, 1.0)
    w = iw.weekly(fut, close, fl, 65).iloc[40:]
    roll = w[w["oi_usual"].notna()]
    assert len(roll) > 15 and roll["expiry"].any() and not roll["expiry"].all() and np.allclose(roll["oi_usual"], roll["oi_chg"]) and (roll["who"] == "").all()


def test_option_reason_is_measured_against_the_usual_week():
    w = iw.weekly(*_data(), 65)
    assert iw.legs_moved(w.iloc[[3]]) == []                    # no year behind it yet: no reason
    for i in range(60, len(w)):
        r = w.iloc[i]
        usual = sum(iw.LEGS[k][1] * r["u_" + k] for k in iw.LEGS)
        assert np.isclose(sum(x["push"] for x in iw.legs_moved(w.iloc[[i]])), 100 * (r["net"] / r["n"] - usual))
    fut, close, fl = _data()
    fl[["cb", "cs", "pb", "ps"]] = [1., 50., 1., 45.]          # selling leads every week, as in the market
    fl.iloc[-5:, 3] = 5.
    fl["n"] = 97.
    assert iw.legs_moved(iw.weekly(fut, close, fl, .01).iloc[[-1]])[0]["what"] == "fewer puts sold"


def _trends(v):
    d = pd.date_range("2023-01-06", periods=len(v), freq="W-FRI")
    w = pd.DataFrame({"close": v, "net": 0., "n": 1., "side": "flat", "who": ""}, index=d)
    return [iw.trend_now(w.iloc[:i], "fut") for i in range(112, len(v) + 1)]


def test_side_holds_until_undone_or_the_peak_is_old():
    """27 Dec 2026: the side used to change when an old high or low merely left the 13-week view."""
    base = np.random.default_rng(1).normal(100, 3, 110)
    got = [x for x in _trends(np.r_[base, 60, 140, np.full(12, 125.), np.linspace(125, 124, 6)]) if "side" in x]
    flips = [(a, b) for a, b in zip(got, got[1:]) if a["side"] != b["side"]]
    for a, b in flips:
        undone = (b["now_v"] - a["start_v"]) * (1 if a["side"] == "up" else -1) <= 0
        assert undone or a["since_peak"] >= iw.pw.WINDOW
    up = [x for x in got if x["side"] == "up" and x["peak_v"] == 140]
    assert len(up) == iw.pw.WINDOW + 1 and all(x["start_v"] == 60 for x in up)


def test_an_index_that_does_not_move_is_no_trend():
    base = np.random.default_rng(1).normal(100, 3, 110)
    assert _trends(np.r_[base, np.full(30, 100.)])[-1] == {"stage": "none"}


def test_a_back_date_does_not_quote_its_own_future():
    up = {"fut": {"stage": "weakening", "side": "up", "back": .18, "start": date(2024, 1, 5), "peak": date(2024, 3, 1),
                  "start_v": 21000., "peak_v": 22400.}, "weeks": [{"end": date(2024, 3, 22)}]}
    assert "swings on 4 indices" not in tab.sentence("Nifty 50", up, None)
    assert "swings on 4 indices" in tab.sentence("Nifty 50", up | {"weeks": [{"end": date(2026, 12, 24)}]}, None)


def test_past_weeks_do_not_change_with_later_data():
    fut, close, fl = _data()
    full = iw.weekly(fut, close, fl, 65)
    cut = full.index[80]
    past = iw.weekly(fut[fut["trade_date"] <= cut], close[:cut], fl[:cut], 65)
    pd.testing.assert_frame_equal(past, full.loc[:cut], check_freq=False)
    for b in ("fut", "opt"):
        assert iw.trend_now(past, b) == iw.trend_now(full.loc[:cut], b)


def test_missing_options_or_close_leave_the_rest_standing():
    fut, close, fl = _data()
    w = iw.weekly(fut, close, fl.iloc[:0], 65)
    assert set(w["opt"]) == {"no data"} and iw.trend_now(w, "opt")["stage"] == "no data"
    assert iw.trend_now(w, "fut")["stage"] != "no data"
    w = iw.weekly(fut, close.drop(close.index[-1]), fl, 65)
    assert w["side"].iloc[-1] == "no data" and w["who"].iloc[-1] == "" and iw.trend_now(w, "fut")["stage"] == "no data"


def test_words():
    k = {"end": date(2026, 12, 24), "sessions": 4, "expiry": False, "gap": False, "open": True, "fut": "down", "who": "new shorts",
         "why": "calls sold", "opt": "down", "oi": 230462.0, "oi_chg": 18502.0, "oi_usual": None, "share": -.637, "ret": -1.74, "pts": -431.2}
    days = {k["end"]: {"rows": [{"day": date(2026, 12, x)} for x in (21, 22, 23, 24)]}}
    r = tab.week_rows([k, k | {"fut": "no data", "who": "", "opt": "quiet", "why": None, "share": None, "ret": None, "pts": None}], days, "Nifty 50")
    assert r[0]["Futures: what happened"] == "▼ SHORT · new shorts" and r[0]["Options: what happened"] == "▼ BEARISH · calls sold"
    assert r[0][tab.WEEK] == "21 Dec - 24 Dec | 4 Sessions so far" and r[0]["Options net"] == "-63%" and r[0]["Usual change"] == ""
    assert r[0]["Nifty 50"] == "▼ -431 · -1.7%" and r[1]["Nifty 50"] == "—"
    assert r[1]["Futures: what happened"] == "—" and r[1]["Options: what happened"] == "· too little traded"
    assert tab.tally({"weeks": 10, "side": 7, "who": {"shorts closing": 5, "new longs": 1}}, "up") == \
        "7 of 10 weeks up: shorts closing 5, new longs 1, unclear 1"
    assert (tab.big(21406776), tab.big(-738000), tab.big(950)) == ("2.1 crore", "7.4 lakh", "950")
    up = {"fut": {"stage": "weakening", "side": "up", "back": .18, "start": date(2026, 10, 1), "peak": date(2026, 12, 11),
                  "start_v": 22422., "peak_v": 25922.}}
    assert "looks back about one month" in tab.sentence("Nifty 50", up, "short")
    assert "looks back about one month" not in tab.sentence("Nifty 50", up, "long")


def _read(fut, close, fl, n=18):
    """weeks (as get_index_weekly makes them) and their days, without a database"""
    w, d = iw.weekly(fut, close, fl, 65), iw.daily(fut, close, fl, 65)
    wk = [{"end": w.index[i].date(), "open": False, "fut": w["side"].iloc[i], "ret": iw.pw._v(w["ret"].iloc[i]), "gap": False}
          | iw.bounds(w.index[i]) for i in range(len(w) - 1, len(w) - 1 - n, -1)]
    return w, wk, iw.day_rows(d, w, wk)


def _with_own(fut, drop=0.0):
    """`gone` = the contracts that settled at that session's close (`all_months`)."""
    return fut.assign(gone=np.where(fut["settle"], drop, 0.0))


def test_the_days_add_up_to_their_week():
    fut, close, fl = _data()
    w, wk, days = _read(_with_own(fut), close, fl)
    for k in wk:
        x, r = days[k["end"]]["rows"], w.loc[pd.Timestamp(k["end"])]
        short = k["end"] == date(2025, 9, 2)                      # Thursday expiries became Tuesday ones
        assert len(x) == (3 if short else 5) and np.isclose(sum(d["oi_chg"] for d in x), r["oi_chg"]) and x[-1]["oi"] == r["oi"]
        assert np.isclose(100 * (np.prod([1 + d["ret"] / 100 for d in x]) - 1), r["ret"])
        want = [4, 0, 1] if short else [2, 3, 4, 0, 1] if k["end"] > date(2025, 9, 2) else [4, 0, 1, 2, 3]
        assert [d["day"].weekday() for d in x] == want and not days[k["end"]]["closed"]


def test_nobody_is_named_on_settlement_or_the_day_after():
    fut, close, fl = _data()
    _, _, days = _read(_with_own(fut, 65e4), close, fl, 60)
    rows = [d for x in days.values() for d in x["rows"]]
    assert any(d["settle"] for d in rows) and all(d["who"] == "" for d in rows if d["settle"] or d["after"])
    assert all(np.isclose(d["left"], 1e4) for d in rows if d["settle"]) and not any(d["left"] for d in rows if not d["settle"])
    assert any(d["who"] for d in rows)
    d = next(x for x in rows if x["settle"])
    t = tab.day_table({"rows": [d]}, tab.week_rows([d | {"end": d["day"], "expiry": True, "oi_usual": None, "gap": False, "open": False}],
                                                   {d["day"]: {"rows": [d]}}, "X")[0], "X")
    assert "expiry day" in t[0]["Futures: what happened"] and t[-1]["Day"] == "Whole week" and set(t[0]) == set(t[-1])


def test_a_holiday_and_a_missing_file_are_told_apart():
    fut, close, fl = _data()
    fut = _with_own(fut)
    d = close.index[iw.week_to(close.index) == iw.week_to(close.index[[-6]])[0]]     # a whole week
    fut, close, fl = fut[fut["trade_date"] <= d[-1]], close[:d[-1]], fl[:d[-1]]
    wed, thu = d[2], d[3]
    close = close.drop(wed)                                                        # no trading on the third day
    fut, fl = fut[~fut["trade_date"].isin([wed, thu])], fl.drop([wed, thu])        # the fourth traded, its file is missing
    _, wk, days = _read(fut, close, fl, 2)
    x = days[wk[0]["end"]]
    assert x["closed"] == [wed.date()] and [d["file"] for d in x["rows"]] == [True, True, False, True]
    assert x["rows"][-1]["span"] == 2
    t = tab.day_table(x, dict.fromkeys(["Day", "Futures: what happened", "Open interest change", "Open interest",
                                        "Options: what happened", "Options net", "X"], ""), "X")
    assert t[2]["Futures: what happened"] == "· no F&O file" and t[2]["X"] != "—" and "2 sessions' change" in t[3]["Day"]


def test_day_text():
    r = lambda d, x, **k: {"day": date(2026, 12, d), "ret": x, "left": None, "oi_chg": 0.} | k                    # noqa: E731
    d = {"rows": [r(21, -.9), r(22, .3), r(23, -.2, left=100., oi_chg=-70.), r(24, -.5)], "closed": [date(2026, 12, 25)], "to_come": []}
    t = tab.day_text("Nifty 50", d, {"fut": "down", "ret": -1.3})
    assert "Biggest down day: Mon 21 Dec" in t[0] and "fell on 3 of 4 days" in t[0] and "took part" not in t[0]
    assert "100 contracts" in t[1] and "rose by 30" in t[1] and t[2] == "No trading: Fri 25 Dec."
    assert "took part of it back" in tab.day_text("X", d, {"fut": "down", "ret": -.5})[0]


def test_reasons_match_the_one_row_rule():
    import numpy as np
    import pandas as pd
    g = np.random.default_rng(3)
    x = pd.DataFrame(g.normal(size=(300, 4)), columns=list(iw.LEGS))
    x["n"] = np.where(np.arange(300) % 17 == 0, 0.0, 8.0)
    for c in iw.LEGS:
        x["u_" + c] = np.where(np.arange(300) % 23 == 0, np.nan, g.normal(size=300) / 5)
    x["opt"] = g.choice(["up", "down", "flat", "quiet", "no data"], 300)
    assert iw.reasons(x) == [iw.reason(x.iloc[[i]], x["opt"].iloc[i]) for i in range(300)]


def test_weeks_since_a_date_start_at_its_week_and_drop_weeks_without_a_side():
    from datetime import date
    from src.dashboard.views.index_weekly_table import known_weeks
    ends = [date(2026, 12, 29), date(2026, 12, 22), date(2026, 12, 15), date(2026, 12, 8)]
    w = [iw.bounds(e) | {"end": e, "fut": s} for e, s in zip(ends, ["down", "no data", "up", "no data"])]
    assert [k["end"] for k in known_weeks(w, date(2026, 12, 16))] == ends[:1]             # nothing older is known here
    assert [k["end"] for k in known_weeks(w, date(2026, 12, 15))] == ends[:3]             # a Tuesday belongs to the week it ends
    assert [k["end"] for k in known_weeks(w, date(2022, 7, 4))] == ends[:3]
    assert known_weeks([], date(2026, 12, 1)) == []


def test_open_interest_by_month_follows_the_contract_through_a_settlement():
    d, e = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-25"]), pd.to_datetime(["2026-11-23", "2026-12-29", "2027-01-25", "2027-02-23"])
    rows = [(0, "near", 0, 100), (0, "next", 1, 80), (0, "far", 2, 10), (1, "settled", 0, 60), (1, "near", 1, 120), (1, "next", 2, 12),
            (2, "near", 1, 125), (2, "next", 2, 14), (2, "far", 3, 2)]
    p = pd.DataFrame([{"trade_date": d[i], "slot": s, "expiry": e[j], "oi": 65. * x} for i, s, j, x in rows]
                     + [{"trade_date": x, "slot": "all", "expiry": e[0], "oi": 9e9} for x in d])
    m = iw.contracts(p, 65)
    got = iw.by_month(m, d[0], d[2], 141., 190.)
    assert [(x["month"], x["oi"], x["chg"]) for x in got] == [("near", 125, 45), ("next", 14, 4), ("far", 2, 2), ("settled", 0, -100)]
    assert sum(x["chg"] for x in got) == 141 - 190                         # adds up to the table's own change
    day = iw.by_month(m, d[0], d[1], 132., 190.)                           # expiry day: the month that ended is gone at its close
    assert [(x["month"], x["oi"], x["chg"]) for x in day] == [("near", 120, 40), ("next", 12, 2), ("settled", 0, -100)]
    assert iw.by_month(m, d[0], d[2], 151., 190.)[-1] | {} == {"month": "other", "expiry": None, "oi": 10., "chg": 10.}
    assert [x["chg"] for x in iw.by_month(m, None, d[0], 190., None)] == [None] * 3 and iw.by_month(m, d[0], pd.Timestamp("2026-11-24"), 1., 1.) == []

    card = tab.month_card({"months": got, "oi": 141., "oi_chg": -49.}, d[2].date(), "Change in the week")
    assert "Near · 29 Dec 2026" in card and ">89%<" in card and "Settled · 23 Nov 2026" in card and ">-100<" in card and ">-49<" in card
    assert tab.month_card({"oi": 5.}, d[2].date(), "x") == "" == tab.month_card({"months": got, "oi": None}, d[2].date(), "x")


def test_options_card_adds_up_to_options_net():
    """The kinds and the expiries are the same trades cut two ways, for a week and for each of its days."""
    fut, close, fl = _data()
    near = fl * .75
    fe = pd.concat({pd.Timestamp("2027-01-05"): near, pd.Timestamp("2027-01-25"): fl - near}, names=["e", "d"]).swaplevel().sort_index()
    w, d = iw.weekly(fut, close, fl, 65), iw.daily(_with_own(fut), close, fl, 65)
    wk, dy = iw.by_expiry(fe, weeks=True), iw.by_expiry(fe)
    for x, exp in ((w.iloc[-1], wk[iw.week_to(w.index[-1:])[0]]), (d.iloc[-1], dy[d.index[-1]])):
        t = iw.trades(x if "u_cb" in x else pd.concat([x, w.iloc[-1][["u_" + k for k in iw.LEGS]]]), exp, 65, {date(2027, 1, 25)})
        net = sum(iw.LEGS[y["leg"]][1] * y["q"] for y in t["legs"])
        assert np.isclose(net / t["n"], x["share"]) and np.isclose(sum(e["net"] for e in t["exp"]), net)
        assert np.isclose(sum(e["n"] for e in t["exp"]), t["n"]) and [e["monthly"] for e in t["exp"]] == [False, True]
    assert iw.by_expiry(fe.iloc[:0]) == {} and iw.trades(pd.Series({"n": np.nan}), [], 65, set()) is None


def test_a_monthly_expiry_moved_by_a_holiday_is_still_monthly():
    opt = pd.to_datetime(["2026-11-10", "2026-11-17", "2026-11-23", "2026-12-01", "2026-12-29", "2027-06-22", "2027-06-29"])
    assert iw.monthly_expiries(pd.to_datetime(["2026-11-23", "2026-12-29"]), opt) == \
        {date(2026, 11, 23), date(2026, 12, 29), date(2027, 6, 29)}


def test_whole_percents_add_up_to_the_table():
    g = np.random.default_rng(5)
    for _ in range(500):
        x = g.normal(0, .3, g.integers(1, 7))
        got = tab.whole(list(x), x.sum())
        assert sum(got) == int(100 * x.sum()) and all(abs(a - 100 * b) <= 1 for a, b in zip(got, x))
    assert tab.whole([-.637], -.637) == [-63]


def test_options_card_words():
    leg = lambda k, q, u: {"leg": k, "q": q, "usual": u}                                          # noqa: E731
    exp = [{"expiry": date(2026, 12, 22) + pd.Timedelta(days=7 * i), "monthly": i == 1, "net": 10., "n": 100. - i} for i in range(6)]
    r = {"share": .06, "trades": {"n": 1000., "legs": [leg("cb", 50., .1), leg("cs", 40., -.2), leg("pb", -20., 0.), leg("ps", 30., .15)], "exp": exp}}
    c = tab.trade_card(r, "T", date(2026, 12, 28))
    assert "22 Dec 2026 · weekly (expired)" in c and "29 Dec 2026 · monthly<" in c and "Other expiries (2)" in c
    assert "<td>Calls sold</td><td>+40</td><td>-20%</td><td>-4%</td>" in c and "<td>Puts bought</td><td>-20</td><td>+0%</td><td>+2%</td>" in c
    assert "last day, not counted" in tab.trade_card(r | {"last": True}, "T", date(2026, 12, 29))
    few = tab.trade_card(r | {"share": None}, "T", date(2026, 12, 28))
    assert "Too few" in few and "<td>+40</td><td>-20%</td><td>—</td>" in few and "<td>+20</td><td>19%</td><td>—</td>" in few
    assert tab._net(0.9999999999999998) == "+100%" and tab._net(.1499) == "+14%" and tab.whole([1 - 2e-16], 1 - 2e-16) == [100]
    assert tab.trade_card({"share": .1}, "T", date(2026, 12, 28)) == "" == tab.trade_card({"trades": None}, "T", date(2026, 12, 28))


def test_index_move_in_points_has_the_colour_of_its_sign():
    from src.dashboard.views.player_weekly_table import DOWN, SLATE, UP, _colour
    got = [tab._points({"pts": p, "ret": r}) for p, r in ((80.4, .31), (-80.4, -.31), (.2, .001), (-1234.6, -2.04))]
    assert got == ["▲ +80 · +0.3%", "▼ -80 · -0.3%", "■ 0 · 0.0%", "▼ -1,235 · -2.0%"]
    assert [_colour(x) for x in got] == [UP, DOWN, SLATE, DOWN]


def test_usual_change_says_higher_or_lower():
    k = lambda usual, chg, oi: tab._usual({"oi_usual": usual, "oi_chg": chg, "oi": oi})                          # noqa: E731
    assert k(10181., 14494., 201523.) == "+10,181 · higher"
    assert k(-35517., -35061., 187029.) == "-35,517 · same"
    assert k(-37142., -60000., 158836.) == "-37,142 · far lower"
    assert k(-37142., None, None) == "-37,142" and k(None, 5., 9.) == ""


def test_points_of_the_days_add_up_to_the_week():
    fut, close, fl = _data()
    w, wk, days = _read(_with_own(fut), close, fl)
    for k in wk:
        assert np.isclose(sum(d["pts"] for d in days[k["end"]]["rows"]), w.loc[pd.Timestamp(k["end"]), "pts"])
