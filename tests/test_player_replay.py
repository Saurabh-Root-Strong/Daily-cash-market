"""Back date on Big Players: outcomes are counted from the right session and never leak backwards."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.analytics import player_replay as pr
from src.analytics import player_stance as ps
from tests.test_positioning_cycle import _seed, _sessions

IDX = pd.bdate_range("2024-01-01", periods=30)


def _lab(txt):
    m = {"u": "up", "d": "down", "f": "flat", "x": "no data"}
    return pd.Series([m[c] for c in txt], index=IDX[:len(txt)])


@pytest.mark.parametrize("txt,h,same,flip_n,flip_to", [
    ("uuuu", 2, True, None, None), ("uufu", 2, False, 2, "flat"), ("udu", 2, True, 1, "down"),
    ("uu", 2, None, None, None), ("u", 2, None, None, None), ("uxu", 2, True, None, None),
    ("uxxd", 2, None, 3, "down"), ("xuu", 2, None, None, None), ("ffu", 2, False, 2, "up")])
def test_follow(txt, h, same, flip_n, flip_to):
    f = pr.follow(_lab(txt), IDX[0], h)
    assert (f["same"], f["flip_n"], f["flip_to"]) == (same, flip_n, flip_to)


def _px(n=400, seed=1):
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, .01, n)))
    return pd.DataFrame({"open_val": np.r_[100, c[:-1]] * 1.001, "close_val": c}, index=pd.bdate_range("2020-01-01", periods=n))


def test_moves_start_at_that_close_and_at_the_next_open():
    px = _px()
    t = px.index[300]
    rows = {r["h"]: r for r in pr.nifty_next(px, t, pd.Series(1.0, index=px.index))}
    assert rows[2]["from_close"] == pytest.approx(100 * (px.close_val.iloc[302] / px.close_val.iloc[300] - 1))
    assert rows[2]["from_open"] == pytest.approx(100 * (px.close_val.iloc[302] / px.open_val.iloc[301] - 1))
    assert rows[99]["latest"] and rows[99]["date"] == px.index[-1].date()


def test_the_record_uses_only_outcomes_known_that_evening():
    px = _px()
    t, same = px.index[300], pd.Series((np.arange(400) % 3 == 0).astype(float), index=px.index)
    full, cut = (pr.nifty_next(p, t, same.reindex(p.index)) for p in (px, px.iloc[:301]))
    for h in pr.HORIZONS:
        a, b = ({k: v for k, v in next(r for r in x if r["h"] == h).items() if k in ("usual", "times", "up", "base", "real")}
                for x in (full, cut))
        assert a == b and a["times"]
    assert all(r["from_open"] is None for r in cut)                 # nothing after the last session


def test_overlapping_cases_are_not_counted_twice():
    assert pr._apart(np.arange(20), 10) == 2 and pr._apart(np.array([], int), 5) == 0


def test_from_the_database(temp_db):
    from src.analytics import big_players as bp
    from src.dashboard.views import player_back_date as v
    days = _sessions(date(2021, 1, 1), 400)
    _seed(days)
    bp._load_cached.cache_clear()
    sat = next(d for d in days[300:] if d.weekday() == 4) + timedelta(days=1)
    assert pr.session_on_or_before(days[-1], sat) == sat - timedelta(days=1)
    assert pr.session_on_or_before(days[-1], days[0] - timedelta(days=1)) is None
    for d in (days[300], days[-2], days[-1], days[200], days[30]):
        said, rep = ps.get_player_stance(d), pr.get_player_replay(d, days[-1])
        for r in said["rows"]:                                      # the replay starts from the very label the table showed
            for b in ps.BOOKS:
                if r[b]["stance"] != "too small":
                    assert rep["labels"][r["name"], b]["trend"]["label"] == r[b]["stance"]
                    assert rep["labels"][r["name"], b]["short"]["label"] == r[b]["short"]["stance"]
        assert v.story(said, rep) and v.player_rows(said, rep) and v.nifty_rows(rep)
        assert list(v.player_rows(said, rep)[0]) == list(v.HELP) and list(v.nifty_rows(rep)[0]) == list(v.N_HELP)
    assert "error" in pr.get_player_replay(sat, days[-1])


@pytest.mark.parametrize("label,move,want", [
    ("up", 1.0, "their way"), ("down", 1.0, "against them"), ("down", -1.0, "their way"), ("up", .05, "about flat"),
    ("flat", 1.0, "no side"), ("up", None, "not known yet"), ("no data", 1.0, "—")])
def test_way(label, move, want):
    from src.dashboard.views.player_back_date import _way
    assert _way(label, move).endswith(want)
