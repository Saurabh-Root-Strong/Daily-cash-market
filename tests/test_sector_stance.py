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
