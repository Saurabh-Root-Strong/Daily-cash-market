"""F&O Trades: finding the stocks whose near + next month stance turned, on a hand-made panel.

No database: the panel is built row by row with the labels each test needs."""
import numpy as np
import pandas as pd
import pytest

from src.analytics import fno_turns as ft


def _panel(spec: dict, start="2026-01-05", ret=0.01, dates=None):
    """spec = {symbol: [(near, next, far), ...]} one tuple per session; all-months = near."""
    rows = []
    for sym, labs in spec.items():
        days = dates if dates is not None else pd.bdate_range(start, periods=len(labs))
        for d, (n, x, f) in zip(days, labs):
            for slot, lab in (("all", n), ("near", n), ("next", x), ("far", f)):
                rows.append(dict(symbol=sym, inst="FUTSTK", slot=slot, trade_date=d, stance=lab, ret1=ret,
                                 turn=100.0, expiry=pd.Timestamp("2026-12-29"), left=5))
    p = pd.DataFrame(rows)
    for c in ("symbol", "inst", "slot", "stance"):
        p[c] = p[c].astype("category")
    return p


L, S, F = "long", "short", "flat"


def test_joint_label_needs_both_months():
    jf = ft.joint_frame(_panel({"A": [(L, L, L), (L, S, L), (S, S, F), (F, F, F)]}))
    assert list(jf["joint"]) == [L, "mixed", S, F]


def test_window_sees_a_turn_through_flat():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 6 + [(F, F, F), (S, S, S)]}))
    day = jf["trade_date"].max()
    one = ft.turns(jf, day, 1).set_index("symbol")
    assert one.loc["A", "kind"] == "flat→short" and not one.loc["A", "reversal"]
    three = ft.turns(jf, day, 3).set_index("symbol")
    assert three.loc["A", "kind"] == "long→short" and three.loc["A", "reversal"]
    assert three.loc["A", "via"] == F and three.loc["A", "held"] == 1
    assert three.loc["A", "list"] == S


def test_unchanged_and_split_are_not_listed():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 6, "B": [(S, S, S)] * 5 + [(L, S, S)]}))
    assert ft.turns(jf, jf["trade_date"].max(), 3).empty


def test_flat_list_only_from_a_side():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 4 + [(F, F, F)], "B": [(L, S, L)] * 4 + [(F, F, F)]}))
    t = ft.turns(jf, jf["trade_date"].max(), 3).set_index("symbol")
    assert list(t.index) == ["A"] and t.loc["A", "list"] == F


def test_gap_out_of_fno_is_not_a_turn():
    d1 = list(pd.bdate_range("2026-01-05", periods=5))
    d2 = list(pd.bdate_range("2026-04-01", periods=2))
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 5 + [(S, S, S)] * 2}, dates=d1 + d2))
    # 3 sessions back from the last one lies before the gap: no honest comparison
    assert ft.turns(jf, d2[-1], 3).empty
    # and the run after the gap has no 'label before'
    assert pd.isna(jf.loc[jf["trade_date"] == d2[0], "prev_lab"]).all()


def test_price_since_the_turn_close():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 5 + [(S, S, S)] * 3}, ret=0.01))
    t = ft.turns(jf, jf["trade_date"].max(), 5).set_index("symbol")
    # turned on session 6; two more sessions of +1% after its close
    assert t.loc["A", "since"] == pytest.approx(1.01 ** 2 - 1, rel=1e-6)
    assert t.loc["A", "since_sig"] < 0 and t.loc["A", "held"] == 3


def test_odds_use_only_outcomes_known_by_the_day():
    labs = ([(L, L, L)] * 3 + [(S, S, S)] * 8) * 3
    jf = ft.joint_frame(_panel({"A": labs}))
    ev = ft.events(jf, 1)
    assert set(ev["kind"]) == {"long→short", "short→long"}
    day = ev.loc[ev["kind"] == "long→short", "trade_date"].iloc[-1]
    o = ft.kind_odds(ev, day).set_index("kind")
    # the last long→short turn is on `day`: its 5-session outcome is not known yet
    known = ev[(ev["kind"] == "long→short") & (ev["o5"] <= day)]
    assert o.loc["long→short", "n"] == len(known) < (ev["kind"] == "long→short").sum()
    assert o.loc["long→short", "lasted"] == 1.0          # SHORT runs last 8 sessions here


def test_stock_record_counts_the_run():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 3 + [(S, S, S)] * 4 + [(L, L, L)] * 2}))
    ev = ft.events(jf, 1)
    h = ft.stock_turns(jf, ev, "A", jf["trade_date"].max())
    assert list(h["now"]) == [L, S]                        # newest first
    assert h.loc[1, "lasted"] == 4 and h.loc[1, "next_lab"] == L and not h.loc[1, "ongoing"]
    assert h.loc[0, "ongoing"] and h.loc[0, "lasted"] == 2
    # SHORT stood 4 sessions; the move runs to the close of the session it changed (5 returns of +1%)
    assert h.loc[1, "move"] == pytest.approx(1.01 ** 4 - 1, rel=1e-6) and h.loc[1, "move_sig"] < 0
    assert h.loc[0, "move"] == pytest.approx(1.01 ** 1 - 1, rel=1e-6)


def test_on_live_panel_if_present():
    import glob
    f = glob.glob("data/futures_stance/panel_v6_*.parquet")
    if not f:
        pytest.skip("no cached stance panel")
    p = pd.read_parquet(f[0])
    jf = ft.joint_frame(p)
    day = jf["trade_date"].max()
    for w in ft.WINDOWS:
        t = ft.turns(jf, day, w)
        assert t["symbol"].is_unique
        assert (t["now"] != t["was"]).all()
        assert set(t["list"]) <= {L, S, F}
        # every listed label is the panel's own near and next label that day
        today = p[(p["trade_date"] == day) & p["slot"].isin(["near", "next"])]
        lab = today.pivot_table(index="symbol", columns="slot", values="stance", aggfunc="first", observed=True)
        assert (lab.loc[t["symbol"], "near"].astype(str).values == t["now"].values).all()
        assert (lab.loc[t["symbol"], "next"].astype(str).values == t["now"].values).all()
    assert np.isfinite(ft.kind_odds(ft.events(jf, 5), day)["lasted"]).all()


def test_daily_counts_equal_the_lists():
    jf = ft.joint_frame(_panel({"A": [(L, L, L)] * 4 + [(F, F, F), (S, S, S)],
                                "B": [(S, S, S)] * 5 + [(L, L, L)],
                                "C": [(L, L, L)] * 5 + [(F, F, F)],
                                "D": [(L, L, L)] * 6}))
    for w in (1, 3, 5):
        c = ft.daily_counts(jf, w)
        for day in jf["trade_date"].unique()[w:]:
            t = ft.turns(jf, day, w)
            got = t["list"].value_counts() if len(t) else pd.Series(dtype=int)
            for side in ("long", "short", "flat"):
                assert c.loc[day, side] == got.get(side, 0), (w, day, side)
