"""Weekly trend: stage rules, no look-ahead, and words that match the numbers."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.analytics import player_stance as ps, player_weekly as pw
from src.dashboard.views import player_weekly_table as tab
from tests.test_player_stance import _wide


def _series(tail):
    """Two noisy years, then the given last weeks."""
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(0, 40, 100), np.zeros(14), tail]
    return pd.Series(v, index=pd.date_range("2023-01-06", periods=len(v), freq="W-FRI"))


def _last(tail):
    return pw.anchored_frame(_series(tail)).iloc[-1]


def test_stages_through_one_sell_off_and_its_undoing():
    down = [-40, -100, -160, -200]
    for more, stage, side, back in (([], "building", -1, 0), ([-180], "building", -1, .10), ([-160], "weakening", -1, .20),
                                    ([-160, -90], "turning", -1, .55), ([-160, -90, 5], "building", 1, 0)):
        r = _last(down + more)
        assert (r["stage"], r["side"]) == (stage, side), more
        assert abs(r["back"] - back) < 1e-9


def test_a_trend_never_changes_side_unless_undone_or_old():
    """27 Dec 2026 audit: with a sliding window, half the side changes were an old low leaving the window."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        v = np.cumsum(rng.normal(0, 10, 300))
        t = pw.anchored_frame(pd.Series(v))
        side, s, p = (t[c].to_numpy() for c in ("side", "start_i", "peak_i"))
        for i in range(pw.WINDOW + 1, 300):
            if side[i] != side[i - 1]:
                undone = (v[i] - v[s[i - 1]]) * side[i - 1] <= 0
                assert undone or i - p[i - 1] > pw.WINDOW


def test_doing_nothing_does_not_flip_the_trend():
    r = pw.anchored_frame(_series([-300, 50] + [-20] * 12)).iloc[-1]
    assert (r["side"], r["stage"]) == (1, "weakening")


def test_odds_use_only_finished_cases_known_by_then():
    s = pd.Series(np.cumsum(np.random.default_rng(5).normal(0, 10, 900)))
    t = pw.anchored_frame(s)
    full, early = pw.odds(s.to_numpy(), t, "weakening"), pw.odds(s.to_numpy()[:500], t.iloc[:500], "weakening")
    assert early[0] < full[0] and pw.odds(s.to_numpy()[:60], t.iloc[:60], "weakening") is None


def test_clash_with_the_normal_view_is_explained():
    t = {"stage": "weakening", "side": "up", "start": date(2026, 9, 25)}
    assert "since 25 Sep" in tab.clash_text("down", t)
    assert tab.clash_text("up", t) is None and tab.clash_text("down", {"stage": "none"}) is None


def test_quiet_position_is_no_trend():
    assert _last([1, 2, 1])["stage"] == "none"


def test_no_look_ahead():
    s = _series([-40, -100, -160, -200, -90, 30, 80])
    full = pw.anchored_frame(s)
    for n in (90, 118, 120):
        pd.testing.assert_frame_equal(full.iloc[:n], pw.anchored_frame(s.iloc[:n]), check_freq=False)


def _px(idx):
    return pd.DataFrame({"open_val": 100.0, "close_val": np.linspace(100, 120, len(idx))}, index=idx)


def test_weeks_add_up_and_labels_never_oppose_the_contracts():
    w = _wide()
    idx = w["FII"].index
    rows = pw.weekly_rows(w, ps.build(w), _px(idx), pd.DatetimeIndex([idx[-8]]), "FII")
    assert len(rows) == pw.SHOW_WEEKS and rows[0]["end"] == idx[-1].date()
    assert sum(k["expiry"] for k in rows) == 1
    for new, old in zip(rows, rows[1:]):
        assert abs(new["net"] - old["net"] - new["net_chg"]) < 1e-6
        assert abs(new["long_chg"] - new["short_chg"] - new["net_chg"]) < 1e-6
    for k in rows:
        assert k["fut"] == "flat" or (k["net_chg"] > 0) == (k["fut"] == "up")
        assert not (k["expiry"] and k["how"])


def test_one_bad_file_does_not_blank_the_trend():
    w = _wide()
    w["Pro"].iloc[-10, 0] += 500_000                      # unbalanced: that session is void
    fr = ps.build(w)
    assert pw.trend_now(pw._levels(w, fr, "FII")["fut"])["stage"] != "no data"
    w["Pro"].iloc[-1, 0] += 500_000                       # the latest one void: say so, do not show an old trend
    assert pw.trend_now(pw._levels(w, ps.build(w), "FII")["fut"])["stage"] == "no data"


def test_week_still_open(monkeypatch):
    from src.analytics import options_board as ob
    monkeypatch.setattr(ob, "_holidays", lambda: frozenset({date(2026, 12, 25)}))
    monkeypatch.setattr(ob, "_session_days", lambda: [date(2024, 3, 28), date(2024, 4, 1), date(2024, 4, 2)])
    assert not pw._week_open(pd.Timestamp("2024-03-28"))   # Good Friday 2024, not in the holiday file
    assert pw._week_open(pd.Timestamp("2024-04-01"))
    assert not pw._week_open(pd.Timestamp("2026-12-24"))   # Friday is a holiday: the week is over
    assert pw._week_open(pd.Timestamp("2026-12-23"))
    assert not pw._week_open(pd.Timestamp("2026-11-08"))   # a Sunday session


def test_words():
    t = {"stage": "weakening", "side": "down", "back": .24, "start": date(2026, 8, 7), "start_v": -150058.0,
         "peak": date(2026, 9, 25), "peak_v": -312001.0, "now_v": -272999.0, "since_peak": 3, "weeks": 1}
    assert tab.trend_word("fut", t) == "▼ SELLING · WEAKENING"
    txt = tab.weekly_text("FII", {"fut": t})[0]
    assert "sold a net 161,943 contracts from 07 Aug to 25 Sep" in txt and "24% has been bought back" in txt
    assert tab.trend_rows({"fut": t, "opt": {"stage": "no data"}}, True)[1]["Main trend"] == "· too small"
    assert set(tab.trend_rows({"fut": t, "opt": t}, False)[0]) == set(tab.T_HELP)


def test_colour_is_the_side_and_fades_with_the_stage():
    """BUYING must never look red, nor SELLING green, at any stage."""
    for side, rgb in (("up", "22,163,74"), ("down", "220,38,38")):
        got = [tab._colour(tab.trend_word(b, {"stage": s, "side": side}))
               for b in ("fut", "opt") for s in ("weakening", "turning")]
        assert all(rgb in c for c in got) and len(set(got)) == 2
        assert tab._colour(tab.trend_word("fut", {"stage": "building", "side": side})) == {"up": tab.UP, "down": tab.DOWN}[side]


def test_parts_add_up_to_the_net_change():
    """Longs/shorts and the four option parts must explain exactly the move the table shows."""
    from src.analytics import player_legs as pl
    w = _wide()
    fr, legs = ps.build(w), pl.leg_levels(w)
    a, b = w["FII"].index[-40], w["FII"].index[-1]
    for p in ps.PLAYER_ORDER:
        lv = pw._levels(w, fr, p)
        for book in ps.BOOKS:
            parts = pl.moved(legs[p, book], book, a, b)
            assert abs(sum(x["push"] for x in parts) - (lv[book][b] - lv[book][a])) < 1e-6
            assert all(x["size"] == abs(x["push"]) for x in parts)
    assert pl.moved(legs["FII", "fut"], "fut", "1999-01-01", b) == []


def test_words_name_what_was_bought_or_sold():
    legs = pd.DataFrame({"fut_idx_long": [20., 36., 23.], "fut_idx_short": [350., 110., 152.]},
                        index=pd.to_datetime(["2026-09-25", "2026-11-13", "2026-12-24"])) * 1000
    t = {"stage": "weakening", "side": "up", "back": .21, "start": date(2026, 9, 25), "start_v": -330000.,
         "peak": date(2026, 11, 13), "peak_v": -74000., "now_v": -129000., "since_peak": 6, "weeks": 2}
    r = tab.trend_rows({"fut": t, "opt": {"stage": "no data"}}, False, {"fut": legs})[0]
    assert r["What made the move"] == "shorts closed 240,000 · longs added 16,000"
    assert r["What is undoing it"] == "shorts added 42,000 · longs closed 13,000"
    txt = tab.weekly_text("FII", {"fut": t}, {"fut": legs})[0]
    assert "mostly old short bets being closed, not new long bets" in txt and "mostly new short bets" in txt
    sell = [{"what": "shorts added", "size": 182., "push": -182.}, {"what": "longs added", "size": 20., "push": 20.}]
    assert tab.parts_text("fut", sell, "down") == "shorts added 182 (but longs added 20)"


def test_weeks_come_before_the_main_trend(monkeypatch):
    """The user's order (27 Dec 2026), and every shown week with an options side names its reason."""
    from src.analytics import player_legs as pl
    from src.dashboard.cache import queries as q
    w = _wide()
    fr, idx, seen = ps.build(w), w["FII"].index, []
    v = {"FII": {b: pw.trend_now(s) for b, s in pw._levels(w, fr, "FII").items()}
         | dict(zip(("weeks", "days"), _days(w)))}
    monkeypatch.setattr(q, "cached_player_weekly", lambda d, weeks: v)
    monkeypatch.setattr(q, "cached_player_legs", lambda d: pl.leg_levels(w))
    monkeypatch.setattr(tab, "_table", lambda rows, *a, **k: seen.append(rows))
    tab.render_weekly({"name": "FII", "fut": {"stance": "up"}, "opt": {"stance": "up"}}, idx[-1].date())
    weeks, trend = seen
    assert len(weeks) == pw.SHOW_WEEKS and "Week" in weeks[0] and "Main trend" in trend[0]
    assert all(" · " in k["Options"] for k in weeks if k["Options"][0] in "▲▼")


def test_week_columns_have_help():
    w = _wide()
    assert set(tab.week_rows(*_days(w), False)[0]) == set(tab.W_HELP)


def test_week_is_written_first_to_last_trading_day():
    k = {"end": date(2026, 12, 18), "open": False, "gap": False}
    d = {"rows": [{"day": date(2026, 12, 14 + i)} for i in range(5)]}
    assert tab.week_span(k, d) == "14 Dec - 18 Dec | 5 Sessions"
    assert tab.week_span(k, d, True) == "14 Dec - 18 Dec 2026 | 5 Sessions"
    assert tab.week_span(k | {"open": True}, {"rows": d["rows"][1:]}) == "15 Dec - 18 Dec | 4 Sessions so far"
    assert tab.week_span(k, {"rows": d["rows"][4:]}) == "18 Dec | 1 Session"
    assert tab.week_span(k | {"end": date(2026, 12, 17)}, d) == "14 Dec - 18 Dec | 5 Sessions · numbers to 17 Dec"


def test_days_open_right_under_the_ticked_week():
    """Tick, tick another, untick, Close: the box always sits under its own row and no week is lost or doubled."""
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from tests.test_player_weekly import _days, _wide, tab
        seen = st.session_state["seen"] = []
        tab._table = lambda rows, h, *a, key=None, tick=None, **k: seen.append((key, tick, [r.get("Week") or r["Day"] for r in rows]))
        weeks, days = _days(_wide())
        tab._weeks("FII", {"weeks": weeks, "days": days}, False, {}, weeks[0]["end"])
        for k in [k for k in st.session_state if k.startswith("bp_week_FII") and k not in [x[0] for x in seen]]:
            del st.session_state[k]                           # Streamlit drops the state of a table no longer drawn
    real = tab._table
    try:
        at = AppTest.from_function(app).run()
        assert not at.exception
        (key, _, full), = at.session_state["seen"]
        names = [x[2:] for x in full]

        def click(key, rows):
            at.session_state[key] = {"selection": {"rows": rows}}
            at.run()
            assert not at.exception
            return at.session_state["seen"]
        last = len(names) - 1
        for first, then in ((3, 7), (0, last), (last, 0)):
            seen = click(key, [first])
            assert seen[0][1] == first and seen[0][2][-1] == "▾ " + names[first] and seen[1][2][-1] == "Whole week"
            assert [x[2:] for x in seen[0][2] + (seen[2][2] if len(seen) > 2 else [])] == names
            seen = click(seen[2][0], [then - first - 1]) if then > first else click(seen[0][0], [then])
            assert seen[0][2][-1] == "▾ " + names[then]
            if then == 7:
                at.button[0].click().run()
                seen = at.session_state["seen"]
            else:
                seen = click(seen[0][0], [])
            assert len(seen) == 1 and seen[0][2] == full
    finally:
        tab._table = real


def _days(w, exp=()):
    idx = w["FII"].index
    fr = ps.build(w)
    weeks = pw.weekly_rows(w, fr, _px(idx), pd.DatetimeIndex(exp), "FII")
    return weeks, pw.day_rows(w, fr, _px(idx), pd.DatetimeIndex(exp), "FII", weeks)


def test_days_add_up_to_the_week():
    weeks, days = _days(_wide())
    for k in weeks:
        r = days[k["end"]]["rows"]
        assert len(r) == k["sessions"] and r[-1]["net"] == k["net"]
        for c in ("long_chg", "short_chg", "net_chg"):
            assert abs(sum(x[c] for x in r) - k[c]) < 1e-6
        assert all(x["fut"] == "flat" or (x["net_chg"] > 0) == (x["fut"] == "up") for x in r)


def test_expiry_days_get_no_side():
    w = _wide()
    d = w["FII"].index[-3]
    for p in w:                                                # a weekly expiry: 40% of every option book goes
        w[p].loc[w[p].index == d, [c for c in w[p] if c.startswith("opt")]] *= .6
    _, days = _days(w, [d])
    r = next(x for v in days.values() for x in v["rows"] if x["day"] == d.date())
    assert (r["fut"], r["opt"], r["how"], r["why"]) == ("expiry", "expiry", None, None)


def test_a_session_without_a_file_is_shown_and_the_next_says_it_covers_two():
    w = _wide()
    end = w["FII"].index[-1]
    i = -2 if end.weekday() else -3
    bad = w["FII"].index[i]
    w["Pro"].loc[bad, "fut_idx_long"] += 500_000
    weeks, days = _days(w)
    allr = [x for v in days.values() for x in v["rows"]]
    assert not next(x for x in allr if x["day"] == bad.date())["file"]
    assert next(x for x in allr if x["day"] == w["FII"].index[i + 1].date())["span"] == 2
    d = days[weeks[0]["end"]]
    assert tab.day_table(d, tab.week_rows(weeks, days, False)[0], False)[-1]["Day"] == "Whole week"


def test_closed_and_coming_days_are_named(monkeypatch):
    from src.analytics import options_board as ob
    monkeypatch.setattr(ob, "_holidays", lambda: frozenset())
    monkeypatch.setattr(ob, "_session_days", lambda: [])
    w = _wide()
    keep = w["FII"].index[w["FII"].index != w["FII"].index[-12]]
    keep = keep[keep <= keep[keep.weekday == 2][-1]]           # the data end on a Wednesday
    gone = w["FII"].index[-12].date()
    weeks, days = _days({p: f.loc[keep] for p, f in w.items()})
    assert [x.weekday() for x in days[weeks[0]["end"]]["to_come"]] == [3, 4] and not days[weeks[0]["end"]]["closed"]
    assert any(gone in v["closed"] for v in days.values())


def test_day_words():
    d = {"rows": [{"day": date(2026, 11, 2 + i), "file": True, "fut": "up", "net_chg": x} for i, x in enumerate((10., 150., -20.))],
         "closed": [date(2026, 11, 6)], "to_come": []}
    a, b = tab.day_text("FII", d, {"fut": "up", "net_chg": 140.})
    assert "Biggest buying day: Tue 03 Nov**, +150 of the week's +140" in a and "on 2 of 3 days, and other days" in a
    assert b == "No trading: Fri 06 Nov."
    d["rows"][1]["fut"] = "expiry"
    a = tab.day_text("FII", d, {"fut": "up", "net_chg": 140.})[0]
    assert "the monthly expiry**" in a and "simply expired" in a and "on 1 of 2 other days" in a and "buying day" not in a


def test_weeks_since_starts_at_the_week_holding_the_date():
    w = _wide()
    fr, px, no = ps.build(w), _px(w["FII"].index), pd.DatetimeIndex([])
    usual, long = (pw.weekly_rows(w, fr, px, no, "FII", n) for n in (pw.SHOW_WEEKS, 104))
    assert long[:len(usual)] == usual                         # a longer table never changes the weeks already shown
    k, day = long[30], long[0]["end"]
    names = [x["Week"] for x in tab.week_rows(long, pw.day_rows(w, fr, px, no, "FII", long), False)]
    assert len(set(names)) == len(names)                      # no two weeks of different years read alike
    assert all((f" {x['end']:%Y} |" in n) == (x["end"].year != day.year) for x, n in zip(long, names))
    mon = tab._monday(k["end"])
    for off in range(7):                                      # any day of that week, its weekend too
        since = mon + timedelta(days=off)
        assert tab.weeks_since(long, since)[-1] == k and tab.weeks_to_read(since, day) == 52
    assert len(tab.weeks_since(long, day)) == 1
    assert tab.weeks_to_read(day - timedelta(weeks=51), day) == 52 and tab.weeks_to_read(day - timedelta(weeks=52), day) == 104


def test_the_date_box(monkeypatch):
    """Empty = 12 weeks; a date = from its week; cleared = 12 again; a page date before the pick clears it."""
    from streamlit.testing.v1 import AppTest

    from src.dashboard.cache import queries as q
    w = _wide()
    fr, px, no = ps.build(w), _px(w["FII"].index), pd.DatetimeIndex([])

    def fake(d, n):
        weeks = pw.weekly_rows(w, fr, px, no, "FII", n)
        return {"FII": {"weeks": weeks, "days": pw.day_rows(w, fr, px, no, "FII", weeks)}}
    monkeypatch.setattr(q, "cached_player_weekly", fake)
    last = w["FII"].index[-1].date()
    monkeypatch.setattr(tab, "FIRST_WEEK", w["FII"].index[60].date())
    monkeypatch.setattr(tab, "_test_day", last, raising=False)

    def app():
        import streamlit as st
        from src.dashboard.cache import queries as q
        from tests.test_player_weekly import tab
        out = tab._pick_since("FII", q.cached_player_weekly(tab._test_day, tab.SHOW_WEEKS)["FII"], tab._test_day)
        st.session_state["n"] = len(out["weeks"])
        assert all(k["end"] in out["days"] for k in out["weeks"])
    at = AppTest.from_function(app).run()
    assert not at.exception and at.session_state["n"] == 12 and "last 12 weeks" in at.markdown[0].value
    at.date_input[0].set_value(last - timedelta(weeks=40)).run()
    assert not at.exception and at.session_state["n"] == 41 and "41 weeks" in at.markdown[0].value
    at.date_input[0].set_value(last).run()
    assert at.session_state["n"] == 1 and "1 week" in at.markdown[0].value
    monkeypatch.setattr(tab, "_test_day", last - timedelta(days=30))
    at.run()
    assert not at.exception and at.date_input[0].value is None and at.session_state["n"] == 12
    at.date_input[0].set_value(last - timedelta(weeks=20)).run()
    at.date_input[0].set_value(None).run()
    assert not at.exception and at.session_state["n"] == 12


def test_legs_reach_back_as_far_as_the_weeks(monkeypatch):
    """Options weeks before May 2026 once lost their reason: the parts were kept for recent sessions only."""
    from src.analytics import player_legs as pl
    w = _wide()
    monkeypatch.setattr(pl, "_load", lambda d: (w, None, None))
    assert len(pl.get_player_legs(date(2026, 12, 24))["FII", "opt"]) == len(w["FII"])


def test_a_side_made_only_by_expiring_contracts_is_no_side():
    """Shorts expire (net goes up) in a week the player was selling: not a BUYING week."""
    w = _wide()
    idx = w["FII"].index
    e = idx[-8]
    wk = idx.to_period("W") == e.to_period("W")
    f = w["FII"]
    for p in w:                                                # one steady seller, then 60% of FII's shorts expire
        w[p].loc[:, ["fut_idx_long", "fut_idx_short"]] = 100_000.
    f.loc[idx[wk][0]:, "fut_idx_short"] += 5_000
    w["Client"].loc[idx[wk][0]:, "fut_idx_long"] += 5_000
    f.loc[e:, "fut_idx_short"] -= 60_000
    w["Client"].loc[e:, "fut_idx_long"] -= 60_000
    rng = np.random.default_rng(1).normal(0, 3_000, len(idx)).cumsum().round()
    rng[idx >= idx[wk][0]] = rng[idx < idx[wk][0]][-1]         # quiet from that week on
    f["fut_idx_long"] += rng
    w["Pro"]["fut_idx_short"] += rng
    ex = pd.DatetimeIndex([e])
    weeks = pw.weekly_rows(w, ps.build(w, ex), _px(idx), ex, "FII")
    k = next(k for k in weeks if k["expiry"])
    days = pw.day_rows(w, ps.build(w, ex), _px(idx), ex, "FII", weeks)
    traded = sum(r["net_chg"] for r in days[k["end"]]["rows"] if r["fut"] != "expiry")
    assert k["net_chg"] > 0 > traded and k["fut"] == "expiry"
    row = tab.week_rows([k | {"fut": "expiry"}], days, False)[0]
    assert row["Futures: what they did"] == "· EXPIRY, NO SIDE"


def test_a_growing_market_book_is_not_bullish():
    """FII holds a big bearish options book and does nothing while everyone else opens contracts: its share
    shrinks every day. Until 27 Dec 2026 that read BULLISH."""
    w = _wide()
    idx = w["FII"].index
    last = idx[-3:]
    for c in ("opt_idx_call_short", "opt_idx_put_long"):
        w["FII"][c] += 2_000_000
        w["Client"]["opt_idx_call_long" if c == "opt_idx_call_short" else "opt_idx_put_short"] += 2_000_000
    for p in w:
        w[p].loc[last, [c for c in w[p] if c.startswith("opt")]] = w[p].loc[last[0] - pd.offsets.BDay(1), [c for c in w[p] if c.startswith("opt")]].to_numpy()
    for i, d in enumerate(last, 1):
        w["Pro"].loc[d, [c for c in w["Pro"] if c.startswith("opt")]] += i * 400_000
    share = ps._shares(w)[0]["FII", "opt"]
    assert share.iloc[-1] > share.iloc[-4]                     # less bearish as a share
    fr = ps.build(w)
    weeks = pw.weekly_rows(w, fr, _px(idx), pd.DatetimeIndex([]), "FII")
    rows = [r for v in pw.day_rows(w, fr, _px(idx), pd.DatetimeIndex([]), "FII", weeks[:2]).values() for r in v["rows"]]
    assert {r["opt"] for r in rows if pd.Timestamp(r["day"]) in last} == {"flat"}


def test_no_minus_zero():
    assert tab._move(-0.04) == "0.0%" and tab._move(-0.06) == "-0.1%" and tab._move(0.3) == "+0.3%"
