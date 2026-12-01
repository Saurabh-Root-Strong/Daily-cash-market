"""Strikes-each-side slider: it changes what is drawn, never what is measured."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import options_board as ob

DAY = pd.Timestamp("2026-11-27")


def board(strikes, center=25_600.0, gap=100.0, dead=(), core=8):
    rows = [dict(trade_date=DAY, K=float(k), side=s, oi=0.0 if k in dead else 100.0 + i, d_oi=10.0, vol=5.0, px=5.0, d_px=1.0,
                 is_new=False) for i, k in enumerate(strikes) for s in ("CE", "PE")]
    live = [k for k in strikes if k not in dead]
    return dict(chain=pd.DataFrame(rows), day=date(2026, 11, 27), center=center, gap=gap,
                ladder=ob.ladder_strikes(live, center, gap, core))


WIDE = list(range(22_000, 29_001, 50))


@pytest.mark.parametrize("band", range(ob.BAND_MIN, ob.BAND_MAX + 1))
def test_every_slider_value(band):
    v = ob.view_ladder(board(WIDE), band)
    ks = v["strikes"]
    assert len(ks) == 2 * band + 1 and v["below"] == v["above"] == band
    assert ks[band] == 25_600 and set(np.diff(ks)) == {100.0}
    m = ob.bucket_map(ks, 25_600)
    n = [list(m.values()).count(x) for x in ("Best", "Better", "Good")]
    assert n == [7, 2 if band == 4 else 4, 0 if band <= 5 else 2 * (band - 5)]


def test_default_is_the_measured_ladder():
    b = board(WIDE)
    assert ob.view_ladder(b, ob.BAND)["strikes"] == b["ladder"]


def test_wider_views_contain_narrower_ones_and_never_touch_the_board():
    b = board(WIDE)
    before = list(b["ladder"])
    v = [set(ob.view_ladder(b, n)["strikes"]) for n in range(4, 21)]
    assert all(x < y for x, y in zip(v, v[1:])) and b["ladder"] == before


def test_chain_that_ends_early_is_counted_on_each_side():
    v = ob.view_ladder(board(list(range(25_300, 27_001, 100))), 20)
    assert (v["below"], v["above"], len(v["strikes"])) == (3, 14, 18)


def test_money_at_the_edge_of_the_chain():
    v = ob.view_ladder(board(list(range(25_600, 27_001, 100))), 6)
    assert v["below"] == 0 and v["above"] == 6 and v["strikes"][0] == 25_600
    m = ob.bucket_map(v["strikes"], 25_600)
    assert ob.drill_strikes(m, "Best", 25_000.0, 25_700.0)[0][0] == 25_600     # nothing below to add


def test_strikes_without_positions_are_not_drawn():
    v = ob.view_ladder(board(WIDE, dead={25_300, 25_900}), 4)
    assert 25_300 not in v["strikes"] and 25_900 not in v["strikes"] and len(v["strikes"]) == 9


@pytest.mark.parametrize("bad,n", [(0, 4), (-3, 4), (1, 4), (21, 20), (500, 20)])
def test_out_of_range_values_are_clamped(bad, n):
    assert len(ob.view_ladder(board(WIDE), bad)["strikes"]) == 2 * n + 1


def test_odd_stock_strikes_fall_back_to_the_listed_ones():
    v = ob.view_ladder(board([412.55, 417.55, 422.55, 427.55], center=422.55, gap=5.0), 10)
    assert len(v["strikes"]) == 4 and (v["below"], v["above"]) == (2, 1)


def test_one_strike_and_no_centre():
    assert ob.view_ladder(board([25_600]), 20)["strikes"] == [25_600.0]
    b = {**board(WIDE), "center": None}
    assert ob.view_ladder(b, 20) == dict(strikes=b["ladder"], below=0, above=0)


def test_sliding_wider_cannot_change_how_a_near_strike_is_judged():
    """The share is always of the core ladder: 22 far strikes must not dilute it away."""
    b = board(WIDE)
    d = ob.apply_states(b["chain"])
    d.loc[(d["K"] == 25_800) & (d["side"] == "CE"), "d_oi"] = 60.0
    yard = {"CE": 20.0, "PE": 20.0}
    far = ob.view_ladder(b, 20)["strikes"]
    a = ob.unusual_cells(d, b["ladder"], yard, 1, 50, b["ladder"])
    w = ob.unusual_cells(d, sorted({*b["ladder"], *far}), yard, 1, 50, b["ladder"])
    assert a[["K", "ratio", "share"]].values.tolist() == w[["K", "ratio", "share"]].values.tolist() != []


def test_far_strike_is_judged_once_it_is_shown():
    b = board(WIDE)
    d = ob.apply_states(b["chain"])
    d.loc[(d["K"] == 27_500) & (d["side"] == "CE"), "d_oi"] = 600.0
    yard = {"CE": 20.0, "PE": 20.0}
    far = ob.view_ladder(b, 20)["strikes"]
    assert ob.unusual_cells(d, b["ladder"], yard, 1, 50, b["ladder"]).empty
    assert ob.unusual_cells(d, far, yard, 1, 50, b["ladder"])["K"].tolist() == [27_500.0]


def test_all_row_adds_up_the_buckets():
    from src.dashboard.views.options_analysis import _all_row
    b = board(WIDE)
    ks = ob.view_ladder(b, 15)["strikes"]
    d = ob.apply_states(b["chain"])
    t = ob.bucket_table(d, ob.bucket_map(ks, 25_600), 25_600)
    r = _all_row(t, ks, 25_600).iloc[0]
    z = d[d["K"].isin(ks)]
    for c, s, col in (("Call OI", "CE", "oi"), ("Put OI", "PE", "oi"), ("Call OI change", "CE", "d_oi"), ("Put volume", "PE", "vol")):
        assert r[c] == pytest.approx(z.loc[z["side"] == s, col].sum())
    assert r["PCR"] == pytest.approx(r["Put OI"] / r["Call OI"]) and r["Strikes"].endswith("(31)")


def test_all_row_survives_an_ex_date_session():
    from src.dashboard.views.options_analysis import _all_row
    b = board(WIDE)
    d = ob.apply_states(b["chain"].assign(d_oi=np.nan))
    t = ob.bucket_table(d, ob.bucket_map(b["ladder"], 25_600), 25_600)
    r = _all_row(t, b["ladder"], 25_600).iloc[0]
    assert np.isnan(r["Call OI change"]) and np.isnan(r["PCR yesterday"]) and r["Today"] == "—"
