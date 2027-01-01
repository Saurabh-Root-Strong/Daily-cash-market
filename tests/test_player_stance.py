"""Player stance table: the guards that keep a label from contradicting what the player did."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import player_stance as ps
from tests.test_positioning_cycle import _seed, _sessions

LEGS = ["fut_idx_long", "fut_idx_short", "opt_idx_call_long", "opt_idx_call_short",
        "opt_idx_put_long", "opt_idx_put_short"]


def _wide(n=400, seed=0):
    """Random balanced books: FII and Client trade against each other, Pro and DII stay flat."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=n)
    x = 100_000 + np.cumsum(rng.normal(0, 2_000, n)).round()
    y = 500_000 + np.cumsum(rng.normal(0, 9_000, n)).round()
    f = lambda *c: pd.DataFrame(dict(zip(LEGS, [np.broadcast_to(np.asarray(v, float), n) for v in c])), index=idx).copy()
    return {"FII": f(x, 100_000, y, 500_000, 500_000, y), "Client": f(100_000, x, 500_000, y, y, 500_000),
            "Pro": f(5e4, 5e4, 1e5, 1e5, 1e5, 1e5), "DII": f(3e4, 3e4, 10, 10, 10, 10)}


def test_shares_sum_to_zero_and_label_never_opposes_the_change():
    fr = ps.build(_wide())
    for b in ps.BOOKS:
        tot = sum(fr[p, b]["share"] for p in ps.PLAYER_ORDER)
        assert np.nanmax(np.abs(tot)) < 1e-9
        g = fr["FII", b]
        assert (g.loc[g.stance == "up", "chg"] > 0).all() and (g.loc[g.stance == "down", "chg"] < 0).all()


def test_scaling_every_book_changes_nothing():
    """A lot-size cut or an expiry that shrinks all books alike must not move a stance."""
    w = _wide()
    a = ps.build(w)
    cut = w["FII"].index[300]
    for p in w:
        w[p].loc[w[p].index >= cut] *= 1.7
    b = ps.build(w)
    pd.testing.assert_series_equal(a["FII", "opt"]["stance"], b["FII", "opt"]["stance"])
    x, y = a["FII", "fut"], b["FII", "fut"]
    pd.testing.assert_series_equal(x["share"], y["share"])
    changed = x["stance"] != y["stance"]                   # an unknown lot change may only ever say FLAT
    assert (x["stance"].eq("flat") | y["stance"].eq("flat"))[changed].all()


def test_futures_label_never_points_against_the_contracts():
    w = _wide()
    for p in w:                                            # an expiry: every book but FII's net shrinks
        if p in ("Pro", "DII"):
            w[p].loc[w[p].index >= w[p].index[390], LEGS[:2]] *= 0.1
    for p in w:
        g, net = ps.build(w)[p, "fut"], w[p]["fut_idx_long"] - w[p]["fut_idx_short"]
        for col, n in (("stance", ps.TREND_N), ("recent", ps.RECENT_N)):
            d = (net * np.where(net.index < pd.Timestamp("2025-12-30"), 75 / 65, 1)).diff(n)
            assert (d[g[col] == "up"] > 0).all() and (d[g[col] == "down"] < 0).all()


def test_no_look_ahead():
    w = _wide()
    full, cut = ps.build(w), ps.build({p: g.iloc[:330] for p, g in w.items()})
    for k in full:
        pd.testing.assert_frame_equal(full[k].iloc[:330], cut[k], check_freq=False)


def test_unbalanced_or_missing_file_gives_no_stance():
    w = _wide()
    w["Pro"].iloc[-1, 0] += 50_000
    fr = ps.build(w)
    assert {fr[p, "fut"]["stance"].iloc[-1] for p in w} == {"no data"}
    assert fr["FII", "opt"]["stance"].iloc[-1] != "no data"         # the options half is still good
    w = _wide()
    w["DII"].iloc[-1] = np.nan
    assert {ps.build(w)[p, "fut"]["stance"].iloc[-1] for p in w} == {"no data"}


@pytest.mark.parametrize("fut,opt,nf,no,want", [
    ("down", "down", -5, -5, "bearish"), ("up", "flat", -5, -5, "less bearish"),
    ("down", "too small", 5, -1, "less bullish"), ("up", "up", 5, 5, "bullish"),
    ("up", "down", 5, 5, "mixed"), ("flat", "flat", -5, 5, "no change"),
    ("flat", "up", 5, -5, "less bearish"), ("no data", "up", 0, 0, "no data")])
def test_view(fut, opt, nf, no, want):
    assert ps.view_of(fut, opt, nf, no)[0] == want


def test_board_and_table_from_the_database(temp_db):
    from src.analytics import big_players as bp
    from src.dashboard.views.player_stance_table import HELP, table_rows
    days = _sessions(date(2021, 1, 1), 400)
    _seed(days)
    bp._load_cached.cache_clear()
    v = ps.get_player_stance(days[-1])
    assert v["data_date"] == days[-1] and [r["name"] for r in v["rows"]] == ps.PLAYER_ORDER
    for r in v["rows"]:
        for b in ps.BOOKS:
            assert r[b]["pressure"] is None or 0 <= r[b]["pressure"] <= 1
    fii, client = v["rows"][0], v["rows"][2]
    assert {fii["fut"]["stance"], client["fut"]["stance"]} in ({"up", "down"}, {"flat"})
    assert list(table_rows(v)[0]) == list(HELP)
    short = ps.get_player_stance(days[40])                    # too little history: dashes, no crash
    assert all(r["view"] == "no data" for r in short["rows"]) and table_rows(short)[0]["Futures stance"] == "—"


def _row(fut="down", opt="flat", f5="down", o5="down", how="new shorts"):
    return {"name": "FII", "fut": {"stance": fut, "recent": f5, "how": how}, "opt": {"stance": opt, "recent": o5}}


def test_tile_words_come_from_the_table_row():
    from src.dashboard.views.player_stance_table import tile_words
    w = tile_words(_row())
    assert w["five"] == "NEW SHORTS" and "FLAT" in w["opt"] and "bearish" in w["opt"] and w["opt_side"] == "down"
    assert tile_words(_row(how=None))["five"] == "SELLING"               # monthly expiry: side only
    assert tile_words(_row(f5="flat", how=None))["five"] == "FLAT"
    assert "too small" in tile_words(_row(opt="too small", o5="too small"))["opt"]
    none = tile_words(_row("no data", "no data", "no data", "no data", None))
    assert none["five"] is None and none["opt"] is None


def test_swing_note_only_when_the_names_differ():
    from src.dashboard.views.big_players_page import _swing_note
    d = date(2026, 12, 22)
    cur = {"scenario": "FII-backed rally", "dir": 1, "extreme_close": 100.0, "move_pct": 14.5, "start": date(2026, 10, 8)}
    pb = {"current_leg": cur, "leg_pct": 3.0, "data_date": d}
    note = _swing_note({"data_date": d}, pb, {"name": "FII-backed fall"})
    assert "dip inside it" in note and "below about 97" in note
    assert _swing_note({"data_date": d}, pb, {"name": "FII-backed rally"}) == ""
    assert _swing_note({"data_date": date(2026, 12, 21)}, pb, {"name": "FII-backed fall"}) == ""
    assert _swing_note({"data_date": d}, {**pb, "current_leg": None}, {"name": "FII-backed fall"}) == ""
    assert "dip" not in _swing_note({"data_date": d}, pb, {"name": "Rally against FII"})


def _render(temp_db, monkeypatch, stance_edit=lambda v: v):
    from streamlit.testing.v1 import AppTest
    from src.analytics import big_players as bp
    days = _sessions(date(2021, 1, 1), 400)
    _seed(days)
    bp._load_cached.cache_clear()
    a, v = bp.get_player_actions(days[-1]), stance_edit(ps.get_player_stance(days[-1]))

    def app(a, v):
        from src.dashboard.views.big_players_page import render_today
        render_today(a, None, v)
    t = AppTest.from_function(app, args=(a, v), default_timeout=60).run()
    assert not t.exception
    return " ".join(m.value for m in t.markdown)


def test_tiles_render_with_and_without_the_table(temp_db, monkeypatch):
    html = _render(temp_db, monkeypatch)
    assert "THAN USUAL" in html or "ABOUT USUAL" in html
    assert html.count("biggest net position today") == 1 and "tilted" not in html


@pytest.mark.parametrize("edit", [lambda v: None, lambda v: {"error": "x"},
                                  lambda v: {**v, "data_date": date(2020, 1, 1)}])
def test_tiles_ignore_a_missing_or_other_day_table(temp_db, monkeypatch, edit):
    html = _render(temp_db, monkeypatch, edit)
    assert "biggest net position" not in html and "Options:" not in html and "5 DAYS" in html


def test_short_frame_outcome_and_no_look_ahead():
    fr = ps.build(_wide())
    g = fr["FII", "fut"]
    s = ps.short_frame(g)
    i = np.flatnonzero(s["surv"].notna())
    lab = g["recent"].to_numpy()
    assert len(i) > 50 and all(s["surv"].iloc[k] == (lab[k + ps.SHORT_H] == lab[k]) for k in i)
    assert s["surv"].iloc[-ps.SHORT_H:].isna().all()
    pd.testing.assert_frame_equal(ps.short_frame(g.iloc[:350])[ps.SF], s[ps.SF].iloc[:350], check_freq=False)


def test_nifty_after_counts_only_known_outcomes():
    idx = pd.bdate_range("2022-01-03", periods=200)
    lab = pd.Series(np.where(np.arange(200) % 4 < 2, "up", "down"), index=idx)
    px = pd.DataFrame({"open_val": 100.0, "close_val": 100.0 + np.arange(200)}, index=idx)
    k = ps.nifty_after(lab, px)
    assert k["up"] == k["base"] == 100 and not k["real"] and k["days"] == 98     # the last 2 days are not known
    lab.iloc[-1] = "no data"
    assert ps.nifty_after(lab, px) is None


@pytest.fixture
def board(temp_db):
    from src.analytics import big_players as bp
    days = _sessions(date(2021, 1, 1), 400)
    _seed(days)
    bp._load_cached.cache_clear()
    return days


def test_detail_second_row_equals_the_main_table(board):
    from src.dashboard.views.player_stance_table import D_HELP, detail_rows, detail_text, table_rows
    for d in (board[-1], board[200], board[40], board[1]):
        v = ps.get_player_stance(d)
        for main, r in zip(table_rows(v), v["rows"]):
            short, normal = detail_rows(r)
            assert list(short) == list(normal) == list(D_HELP)
            for c in set(main) & set(normal):
                assert main[c] == normal[c]
            assert detail_text(r)


@pytest.mark.parametrize("s,n,want", [
    ("down", "down", "both reads say SELLING"), ("up", "down", "go against"), ("flat", "down", "nothing clear in the last 5"),
    ("up", "flat", "not enough to give"), ("flat", "flat", "no side in either"), ("no data", "up", "not enough complete history")])
def test_detail_text(s, n, want):
    from src.dashboard.views.player_stance_table import detail_text
    r = {"name": "FII", "nifty": None, "fut": {"short": {"stance": s}, "stance": n},
         "opt": {"short": {"stance": "too small"}, "stance": "too small"}}
    (line,) = detail_text(r)
    assert want in line


def test_futures_and_options_are_compared_on_their_own():
    """31 Dec 2026: futures FLAT then SELLING, options BEARISH twice, read "both reads point the same way"."""
    from src.dashboard.views.player_stance_table import detail_text
    a, b = detail_text({"name": "FII", "nifty": None, "fut": {"short": {"stance": "flat"}, "stance": "down"},
                        "opt": {"short": {"stance": "down"}, "stance": "down"}})
    assert "SELLING in the normal view, but nothing clear" in a and b == "**Options: both reads say BEARISH.**"


def test_page_order_table_then_fii_futures_then_fii_options(monkeypatch):
    """The user's order (26 Dec 2026): player table, graph A1, graph A2, then everything else."""
    from datetime import date as D
    from src.dashboard.cache import queries as q
    from src.dashboard.views import big_players_page as bp, fao_tracker as ft
    from src.dashboard.views import player_back_date as pbd, player_stance_table as pst
    seen = []
    pb = {"legs": [1], "books": {"fut": {}, "opt": {}}}
    monkeypatch.setattr(q, "cached_player_actions", lambda d: {"data_date": d})
    monkeypatch.setattr(q, "cached_scenario_playbook", lambda d: pb)
    monkeypatch.setattr(pbd, "pick_date", lambda d: d)
    monkeypatch.setattr(ft, "_render_data_freshness", lambda *a: None)
    monkeypatch.setattr(pst, "render_player_stance", lambda d: seen.append("table"))
    monkeypatch.setattr(bp, "_book_view", lambda p, k: k)
    monkeypatch.setattr(bp, "_render_book_graph", lambda k, number: seen.append(f"{number} {k}"))
    monkeypatch.setattr(bp, "render_today", lambda *a: seen.append("today"))
    monkeypatch.setattr(bp, "render_playbook", lambda p: seen.append("playbook"))
    ft.render(D(2026, 12, 24))
    assert seen == ["table", "A1 fut", "A2 opt", "today", "playbook"]


def test_the_trend_window_always_holds_one_expiry():
    """23 Dec 2026: the window started on the expiry day itself, held none, and three of four labels jumped for one day."""
    s = pd.Series(False, index=pd.bdate_range("2026-01-01", periods=140))
    hits = [20, 38, 62, 63, 88, 107]                           # 18 to 25 sessions apart; 62 + 63 = one late file
    s.iloc[hits] = True
    base = ps.cycle_base(s)
    for t in range(45, 125):
        inside = [h for h in hits if base[t] < h <= t and h != 63]
        assert len(inside) == 1, (t, base[t])
        assert 15 <= t - base[t] <= 27
    assert (ps.cycle_base(s & False)[21:] == np.arange(119)).all() and (ps.cycle_base(s)[:20] == -1).all()


def test_expiry_does_not_flip_the_futures_label():
    """The near-month contracts of every player expire together; nobody trades. No label may change side on it."""
    w = _wide()
    idx = w["FII"].index
    ex = idx[[*range(15, 380, 23)]]
    fr = ps.build(w, ex)
    s = fr["FII", "fut"]
    b = s["base"].to_numpy()
    for t in range(200, 400):
        assert sum((ex > idx[b[t]]) & (ex <= idx[t])) == 1
    g = s[s.stance == "up"]
    assert (g.chg > 0).all()


def test_calendar_knows_only_what_was_known(monkeypatch):
    """Before 2022 the dates are rebuilt by rule: a mid-month back date once counted as an expiry day itself.
    A contract NSE moved to another day (25 Sep 2025 -> 30 Sep) keeps its old date on older rows: not an expiry."""
    from src.analytics import positioning_cycle as pc
    none = pd.DataFrame({"expiry_date": [], "last_seen": []})
    monkeypatch.setattr(pc, "query_dataframe", lambda *a: none)
    sess = pd.bdate_range("2020-01-01", "2020-03-11")
    assert max(pc.expiry_calendar(date(2020, 3, 11), sess)) == date(2020, 2, 27)
    assert max(pc.expiry_calendar(date(2020, 3, 26), pd.bdate_range("2020-01-01", "2020-03-26"))) == date(2020, 3, 26)
    rows = pd.DataFrame({"expiry_date": ["2023-05-25", "2023-06-28", "2023-06-29", "2025-08-28", "2025-09-25", "2025-09-30"],
                         "last_seen": ["2023-05-25", "2023-06-28", "2023-06-27", "2025-08-28", "2025-07-31", "2025-09-30"]})
    monkeypatch.setattr(pc, "query_dataframe", lambda *a: rows)
    got = {d for d in pc.expiry_calendar(date(2025, 10, 1), pd.bdate_range("2023-05-01", "2025-10-01")) if d >= date(2023, 5, 25)}
    assert got == {date(2023, 5, 25), date(2023, 6, 28), date(2025, 8, 28), date(2025, 9, 30)}
