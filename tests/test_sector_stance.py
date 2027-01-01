"""Sector stance board: weights, rule, tenure, sorting, pressure and replay on synthetic data."""
import numpy as np
import pandas as pd

from src.analytics import sector_stance as sst


def _stocks(weights: dict, sector="S", i=0):
    return pd.DataFrame({"symbol": list(weights), "sector": sector, "i": i,
                         "w0": list(weights.values()), "vote": True})


def test_cap_weights_respects_cap_and_sums_to_one():
    s = _stocks({"BIG": 100.0, "A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0, "E": 10.0})
    w = sst._cap_weights(s)
    assert abs(w.sum() - 1) < 1e-9
    assert w.max() <= sst.W_CAP + 1e-6
    # the rest share the excess in proportion: all equal here
    assert np.allclose(w.iloc[1:], w.iloc[1])


def test_cap_weights_small_basket_is_equal_weight():
    s = _stocks({"X": 90.0, "Y": 5.0, "Z": 5.0})
    w = sst._cap_weights(s)
    assert np.allclose(w, 1 / 3)


def test_cap_weights_non_voters_get_zero_and_groups_are_separate():
    a = _stocks({"A": 5.0, "B": 5.0, "OFF": 50.0}, "S", 0)
    a.loc[a.symbol == "OFF", "vote"] = False
    b = _stocks({"P": 1.0, "Q": 3.0}, "T", 0)
    w = sst._cap_weights(pd.concat([a, b], ignore_index=True))
    assert w.iloc[2] == 0
    assert abs(w.iloc[:3].sum() - 1) < 1e-9 and abs(w.iloc[3:].sum() - 1) < 1e-9


def _panel(rets: dict, mkt=0.0):
    rows = []
    for sec, r in rets.items():
        for i, x in enumerate(r):
            rows.append({"sector": sec, "i": i, "trade_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                         "ret1": x, "n": 20, "adv": 0.5, "breadth": 0.6, "top_w": 0.2, "turn": 100.0,
                         "deliv": 0.4, "mkt": mkt})
    return sst._derive(pd.DataFrame(rows))


def test_stance_rule_long_short_flat_and_warmup():
    rng = np.random.default_rng(0)
    base = list(rng.normal(0, 0.01, 300))
    a = _panel({"UP": base + [0.02] * 25, "DN": base + [-0.02] * 25, "QUIET": base + [0.0] * 25})
    last = a.groupby("sector").tail(1).set_index("sector")["stance"]
    assert last["UP"] == "long" and last["DN"] == "short"
    assert (a.groupby("sector").head(sst.WARMUP - 2)["stance"] == "no data").all()


def test_tenure_counts_sessions_and_signs_pnl():
    st_ = np.array(["flat", "long", "long", "long"])
    ret = np.array([0.0, 0.01, 0.02, -0.01])
    d = np.array(pd.date_range("2024-01-01", periods=4))
    t = sst._tenure(st_, ret, d)
    assert t["sessions"] == 3 and t["prev"] == "flat" and not t["censored"]
    assert abs(t["since"] - (1.02 * 0.99 - 1)) < 1e-12   # the flip session's own return is not counted
    t2 = sst._tenure(np.array(["short", "short"]), np.array([0.0, -0.02]), d[:2])
    assert t2["censored"] and t2["worked"] > 0


def test_pressure_outcome_is_future_label_and_model_never_sees_later_outcomes():
    rng = np.random.default_rng(1)
    a = _panel({f"S{k}": list(rng.normal(0, 0.01, 600)) for k in range(12)})
    f = sst.pressure_frame(a)
    g = a.sort_values(["sector", "trade_date"]).groupby("sector")
    fut = g["stance"].shift(-sst.PRESS_H)
    ok = fut.notna()
    idx = fut[ok].index
    assert ((f.loc[idx, "surv"] == 1).to_numpy() == (fut[idx] == a.loc[idx, "stance"]).to_numpy()).all()
    day = a["trade_date"].iloc[400]
    b, n = sst.pressure_model(a, day)
    assert b is not None and len(b) == 1 + len(sst.FEATURES)
    # every row it was fitted on has its outcome dated on or before `day`
    used = f[(f["odate"] <= day) & f["stance"].isin(["long", "short"]) & f[sst.FEATURES].notna().all(axis=1)
             & f["surv"].notna()]
    assert n == len(used)


def test_board_order_long_then_short_then_flat_and_replay():
    rng = np.random.default_rng(2)
    base = list(rng.normal(0, 0.01, 300))
    a = _panel({"UP": base + [0.02] * 25, "DN": base + [-0.02] * 25, "QUIET": base + [0.0] * 25,
                "UP2": base + [0.01] * 25})
    day = a["trade_date"].max()
    b = sst.board(a, pd.DataFrame(), day, None)
    order = b["stance"].tolist()
    ranks = [{"long": 0, "short": 1, "flat": 2}.get(x, 3) for x in order]
    assert ranks == sorted(ranks)
    d0 = a["trade_date"].iloc[310]
    said = sst.board(a, pd.DataFrame(), d0, None)
    rep = sst.replay(a, d0, day, said)
    assert len(rep) == len(said) and (rep["after"] == 14).all()


def test_press_word_edges():
    assert sst.press_word(0.49) == "near the flip"
    assert sst.press_word(0.5) == "fading"
    assert sst.press_word(0.65) == "holding"
    assert sst.press_word(0.8) == "firm"
    assert sst.press_word(np.nan) == "—"


def _stock_frame(n_days=300, seed=3):
    """Two sectors; sector S has subsectors A (3 stocks) and B (1 stock)."""
    rng = np.random.default_rng(seed)
    rows = []
    spec = [("S", "A", "A1"), ("S", "A", "A2"), ("S", "A", "A3"), ("S", "B", "B1"), ("T", "C", "C1")]
    for i in range(n_days):
        for sec, sub, sym in spec:
            rows.append({"symbol": sym, "sector": sec, "sub": sub, "i": i,
                         "trade_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                         "r": rng.normal(0.001 if sub == "A" else -0.001, 0.01), "turn": 10.0, "deliv_per": 40.0,
                         "w0": 10.0, "vote": True})
    s = pd.DataFrame(rows)
    s["w"] = sst._cap_weights(s)
    s["w_sub"] = sst._cap_weights(s, ("sector", "sub"))
    s["mom21"] = sst._roll(s["r"], [s["symbol"]], 21, 15, "sum")
    return s


def test_sub_weights_sum_to_one_inside_each_subsector():
    s = _stock_frame(5)
    tot = s.groupby(["sector", "sub", "i"])["w_sub"].sum()
    assert np.allclose(tot, 1.0)
    assert np.allclose(s.loc[s.symbol == "B1", "w_sub"], 1.0)        # single stock carries itself


def test_sub_panel_benchmark_is_parent_sector_and_board_filters_parent():
    s = _stock_frame()
    parent = s.groupby(["sector", "i"]).apply(lambda g: (g["w"] * g["r"]).sum()).rename("ret1").reset_index()
    sp = sst.build_panel(s, level="sub", parent=parent)
    assert set(sp["parent"]) == {"S", "T"} and set(sp["name"]) == {"A", "B", "C"}
    a = sp[sp["sector"] == "S" + sst.SEP + "A"].set_index("i")
    ps = parent[parent.sector == "S"].set_index("i")["ret1"]
    assert np.allclose(a["mkt"], ps.reindex(a.index))
    b = sst.board(sp, s, sp["trade_date"].max(), None, level="sub", parent="S", min_n=sst.SUB_MIN_NAMES)
    assert set(b["name"]) == {"A", "B"}
    one = b[b["name"] == "B"].iloc[0]
    assert one["thin"] and one["members"] == ["B1"]
    assert not any(f.startswith("broad") for f in one["changed"])   # no breadth word on one stock


def test_stock_panel_peers_leave_the_stock_out_and_single_stock_falls_back_to_sector():
    s = _stock_frame(30)
    parent = s.groupby(["sector", "i"]).apply(lambda g: (g["w"] * g["r"]).sum()).rename("ret1").reset_index()
    k = sst.build_stock_panel(s, parent, sector="S", sub="A")
    assert set(k["sector"]) == {"A1", "A2", "A3"}
    x = s[s["sub"] == "A"].pivot(index="i", columns="symbol", values="r")
    a1 = k[k["sector"] == "A1"].set_index("i")
    # 3-stock basket, equal weight: A1's peers = mean of A2 and A3, A1 itself left out
    assert np.allclose(a1["mkt"], (x["A2"] + x["A3"]) / 2)
    assert (a1["bench"] == "peers").all()
    b = sst.build_stock_panel(s, parent, sector="S", sub="B").set_index("i")
    assert (b["bench"] == "sector").all()
    assert np.allclose(b["mkt"], parent[parent.sector == "S"].set_index("i")["ret1"])


def test_stock_board_keeps_illiquid_stocks_after_liquid_ones_and_flags_them():
    s = _stock_frame(300, seed=3)
    s.loc[s.symbol == "A3", "w0"] = 0.4                     # under LIQ_MIN: does not vote
    s.loc[s.symbol == "A3", "vote"] = False
    s["w_sub"] = sst._cap_weights(s, ("sector", "sub"))
    parent = s.groupby(["sector", "i"]).apply(lambda g: (g["w"] * g["r"]).sum()).rename("ret1").reset_index()
    day = s["trade_date"].max()
    b, idle = sst.stock_board(s, parent, day, None, "S", "A")
    assert set(b["sector"]) == {"A1", "A2", "A3"} and idle == []
    a3 = b[b["sector"] == "A3"].iloc[0]
    assert not a3["liquid"] and a3["w_sub"] == 0.0
    for side in ("long", "short", "flat"):
        x = b[b["stance"] == side]
        if len(x) > 1:   # inside a side the illiquid stock comes last
            assert list(x["liquid"]) == sorted(x["liquid"], reverse=True)
    # the stock that stopped printing two sessions ago is 'idle', not on the board
    s2 = s[~((s.symbol == "A2") & (s.i >= 298))]
    b2, idle2 = sst.stock_board(s2, parent, day, None, "S", "A")
    assert "A2" not in set(b2["sector"]) and idle2 == ["A2"]


def test_stock_prices_rewrite_since_the_flip_so_the_columns_agree(monkeypatch):
    b = pd.DataFrame({"sector": ["UP", "DN", "NA"], "stance": ["long", "short", "long"],
                      "flip": pd.to_datetime(["2026-12-01"] * 3), "trade_date": pd.Timestamp("2026-12-16"),
                      "since": [0.5, 0.5, 0.07], "worked": [0.5, -0.5, 0.07]})
    px = pd.DataFrame({"px_now": [110.0, 90.0, np.nan], "px_flip": [100.0, 100.0, np.nan],
                       "px_flip_raw": [200.0, 100.0, np.nan]}, index=b.index)
    monkeypatch.setattr(sst, "stance_prices", lambda rows: px)
    o = sst._with_prices(b)
    assert np.allclose(o["since"][:2], [0.10, -0.10]) and np.allclose(o["worked"][:2], [0.10, 0.10])
    assert o.loc[2, "since"] == 0.07                       # no price: the return-sum version stays


def test_line_only_where_the_stance_group_changes():
    from src.dashboard.views import sector_stance_board as sb
    assert sb._side_starts(["long"] * 6 + ["short"] * 14 + ["flat"] * 4) == [6, 20]
    assert sb._side_starts(["short", "short", "no data"]) == [2]
    assert sb._side_starts(["long"]) == sb._side_starts([]) == sb._side_starts(["flat", "flat"]) == []
    assert sb._side_starts(["long", "short", "long"]) == []                    # not grouped: no lines
    assert sb._side_lines(["long", "short"], 2).count("height:2px") == 1 and sb._side_lines(["long"], 1) == ""


# ── weights: a burst of trading, a long gap ──
def _build(monkeypatch, turn: dict, drop: dict | None = None, n=400, cut=None):
    """build_stocks on invented cash files: {symbol: turnover per session}; `drop` = sessions a stock did not print."""
    days, rng = pd.bdate_range("2024-01-01", periods=n), np.random.default_rng(5)
    r = pd.concat([pd.DataFrame({"symbol": s, "trade_date": days, "r": rng.normal(0, .01, n), "turn": np.asarray(v, float),
                                 "deliv_per": 40.0, "gap": 0.0}).drop(index=(drop or {}).get(s, [])) for s, v in turn.items()])
    if cut is not None:
        r = r[r["trade_date"] <= days[cut]]
    monkeypatch.setattr(sst, "_raw", lambda end: r.copy())
    monkeypatch.setattr(sst, "_names", dict)
    monkeypatch.setattr(sst, "_sector_map", lambda: dict.fromkeys(turn, "S"))
    monkeypatch.setattr(sst, "_sub_map", lambda: dict.fromkeys(turn, "A"))
    monkeypatch.setattr(sst, "_sub_merge", dict)
    return sst.build_stocks(None).set_index(["symbol", "i"])


_TEN = {f"B{k}": [100.0] * 400 for k in range(9)}


def test_a_burst_of_trading_does_not_raise_a_weight_but_a_dry_spell_lowers_it(monkeypatch):
    s = _build(monkeypatch, _TEN | {"HOT": [20.0] * 360 + [900.0] * 40, "DRY": [300.0] * 360 + [30.0] * 40})
    hot, dry, b = (s.loc[(x, 399)] for x in ("HOT", "DRY", "B0"))
    assert hot["w0"] == 900 and hot["wb"] == 20 and np.isclose(hot["w"] / b["w"], 0.2)
    assert dry["wb"] == 30 and np.isclose(dry["w"] / b["w"], 0.3)
    assert np.isclose(s.xs(399, level="i")["w"].sum(), 1)


def test_a_stock_can_vote_on_new_turnover_even_if_its_year_was_idle(monkeypatch):
    s = _build(monkeypatch, _TEN | {"NEW": [0.2] * 360 + [50.0] * 40})
    assert s.loc[("NEW", 399), "vote"] and 0 < s.loc[("NEW", 399), "w"] < 0.001


def test_after_a_long_gap_the_old_turnover_is_forgotten_after_a_short_one_it_is_not(monkeypatch):
    back = [1000.0] * 360 + [50.0] * 40
    s = _build(monkeypatch, _TEN | {"LONG": back, "SHORT": back},
               {"LONG": range(300, 360), "SHORT": range(360 - sst.GAP_NEW, 360)})
    x = s.loc["LONG"]
    assert not x.loc[360:364, "vote"].any() and x.loc[365:, "vote"].all()         # W_MIN sessions, then it counts
    assert (x.loc[365:, "wb"] == 50).all() and x.loc[360:374, "mom21"].isna().all()
    assert s.loc[("SHORT", 361), "wb"] == 1000 and s.loc[("SHORT", 361), "vote"]
    assert np.isnan(s.loc[("SHORT", 360), "r"]) and np.isnan(x.loc[360, "r"])      # the return over a gap never counts


def test_weights_use_nothing_from_today_or_later(monkeypatch):
    t = _TEN | {"HOT": list(np.random.default_rng(1).uniform(5, 500, 400))}
    a, b = _build(monkeypatch, t), _build(monkeypatch, t, cut=300)
    pd.testing.assert_frame_equal(a[a.index.get_level_values("i") <= 300].sort_index(), b.sort_index())
    t2 = t | {"HOT": t["HOT"][:399] + [1e6]}
    assert a.loc[("HOT", 399), "w"] == _build(monkeypatch, t2).loc[("HOT", 399), "w"]


# ── one stock behind a label ──
def _row(rets: dict, w: dict, label=None):
    """(_alone's window, panel rows) of a sector whose last 21 sessions are `rets` per stock with fixed weights."""
    n, base = 300, np.random.default_rng(4).normal(0, .004, 300)
    last = sum(np.full(21, rets[s]) * w[s] for s in rets)
    g = _panel({"S": list(base[:n - 21]) + list(last)})
    i = np.arange(n - 21, n)
    win = pd.concat([pd.DataFrame({"symbol": s, "i": i, "r": rets[s], "_w": w[s]}) for s in rets])
    return win, g


def test_alone_names_the_stock_a_label_rests_on():
    win, g = _row({"X": -0.05, "A": 0.003, "B": 0.003}, {"X": .2, "A": .4, "B": .4})
    a = sst._alone(win, g)
    assert g["stance"].iloc[-1] == "short" and a["alone"] == "X" and a["alone_flips"] and a["alone_label"] == "long"
    assert np.isclose(a["alone_mom"], 21 * .003) and np.isclose(a["alone_pts"], 21 * .2 * -.05)


def test_alone_says_half_the_move_when_the_label_stands_and_nothing_for_a_broad_move():
    win, g = _row({"X": -0.06, "A": -0.01, "B": -0.01}, {"X": .2, "A": .4, "B": .4})
    a = sst._alone(win, g)
    assert a["alone"] == "X" and not a["alone_flips"] and a["alone_label"] == "short" and np.isclose(a["alone_mom"], -.21)
    win, g = _row({"X": -0.01, "A": -0.01, "B": -0.01}, {"X": .2, "A": .4, "B": .4})
    assert sst._alone(win, g)["alone"] is None


def test_alone_survives_a_one_stock_row_no_stocks_and_no_reading():
    win, g = _row({"X": -0.02}, {"X": 1.0})
    assert sst._alone(win, g)["alone"] is None                                      # nothing is left without it
    assert sst._alone(None, g)["alone"] is None and sst._alone(win, g.head(30))["alone"] is None
    assert sst._window(None, g["trade_date"].max()) == {} and sst._window(pd.DataFrame(), None) == {}


def test_one_stock_words_on_the_page_also_with_rows_that_lack_them():
    from types import SimpleNamespace as N

    from src.dashboard.views import sector_stance_board as sb
    r = dict(sector="FMCG", stance="short", mom=-.136, alone="CUPID", alone_pts=-.083, alone_mom=-.06, alone_label="short",
             alone_flips=False)
    assert sb._without(N(**r)) == " · without CUPID -6.0%, still ▼ SHORT"
    assert sb._without(N(**r | {"alone_label": "flat", "alone_flips": True})) == " · without CUPID -6.0%, ■ FLAT"
    assert sb._without(N(**r | {"alone": np.nan})) == sb._without(N(stance="long")) == sb._without(N(**r | {"stance": "flat"})) == ""
    t = pd.DataFrame([r, r | {"sector": "Pharma", "stance": "long", "alone": "SUN", "alone_flips": True, "alone_label": "flat"},
                      r | {"sector": "IT", "alone": None}])
    a, b = sb._alone_note(t)
    assert "Pharma (SUN: ■ FLAT without it)" in a and "FMCG (CUPID -8.3 of -13.6 points)" in b and "IT" not in a + b
    assert sb._alone_note(t.drop(columns="alone")) == []


def test_pressure_learns_from_the_last_two_years_only():
    rng = np.random.default_rng(1)
    a = _panel({f"S{k}": list(rng.normal(0, 0.01, 1500)) for k in range(8)})
    day = a["trade_date"].iloc[1400]
    f = sst.pressure_frame(a)
    ok = (f["odate"] <= day) & f["stance"].isin(["long", "short"]) & f[sst.FEATURES].notna().all(axis=1) & f["surv"].notna()
    want = (ok & (f["trade_date"] > day - pd.DateOffset(years=sst.PRESS_YEARS))).sum()
    b, n = sst.pressure_model(a, day)
    assert b is not None and n == want < ok.sum()
