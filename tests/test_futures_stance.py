"""Futures stance board: the traps a month-by-month table walks into, on a synthetic market.

No database: `_raw` and `_unit_days` are replaced by a generated file with three listed months,
a basis between them (so a price taken across a roll would jump), a perfectly periodic open-
interest cycle (so "as usual" is the only honest word), and optionally a 1:2 split.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analytics import futures_stance as fs


def _market(n_days=520, split_on=None, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    # monthly expiry = last session of each month
    s = pd.Series(days, index=days)
    exps = list(s.groupby([days.year, days.month]).max())
    spot = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
    rows = []
    for i, d in enumerate(days):
        live = [e for e in exps if e >= d][:3]
        if len(live) < 3:
            continue
        front_left = int(((days > d) & (days <= live[0])).sum())
        for k, e in enumerate(live):
            px = spot[i] * (1 + 0.006 * (k + 1))            # carry: each later month dearer
            # periodic OI by slot and front sessions-left (the roll cycle)
            base = {0: 900_000 + 30_000 * front_left, 1: 600_000 - 25_000 * front_left,
                    2: 100_000 + 2_000 * (25 - front_left)}[k]
            oi = max(base, 10_000)
            if split_on is not None and d >= split_on:
                px, oi = px / 2, oi * 2
            rows.append(dict(symbol="TEST", instrument="FUTSTK", trade_date=d, expiry_date=e,
                             close_price=px, contracts=500 + 100 * (2 - k), value_lacs=50.0 * (3 - k),
                             open_interest=float(oi)))
    return pd.DataFrame(rows)


@pytest.fixture
def panel(monkeypatch):
    def make(cash=None, drop=None, leave=None, **kw):
        raw = _market(**kw)
        if drop is not None:                        # sessions the symbol had no futures
            raw = raw[~raw["trade_date"].isin(drop)]
        if leave is not None:                       # its last contract: no later month was ever listed
            raw = raw[(raw["expiry_date"] <= leave) & (raw["trade_date"] <= leave)]
        monkeypatch.setattr(fs, "_raw", lambda end: raw.copy())
        monkeypatch.setattr(fs, "_cash", lambda a, b, ren: None if cash is None else cash.copy())
        units = {("TEST", pd.Timestamp(kw["split_on"]))} if kw.get("split_on") is not None else set()
        monkeypatch.setattr(fs, "_unit_days", lambda a, b: units)
        return fs.build_panel(raw["trade_date"].max())
    return make


def test_returns_never_cross_a_roll(panel):
    p = panel()
    # the basis between months is 0.6%: a price spliced across contracts would show it on roll days
    spot_moves = p[p["slot"] == "all"]["ret1"].abs()
    assert spot_moves.max() < 0.05
    for slot in ("near", "next"):
        s = p[p["slot"] == slot].sort_values("trade_date")
        changed = s["expiry"].ne(s["expiry"].shift()) & (s.index != s.index[0])
        r = s.loc[changed, "ret1"]
        # the slot moves to a contract that traded yesterday: its own return, never the basis
        assert r.notna().all() and r.abs().max() < 0.05, slot
    far = p[p["slot"] == "far"].sort_values("trade_date")
    # the far slot moves to a contract listed that day: nothing to compare with
    assert far.loc[far["age"] == 0, "ret1"].isna().all()


def test_a_month_that_settled_is_not_the_near_month(panel):
    """29 Dec 2026: the page after that close still showed 'near - 29 Dec - expires today', a contract with no life left."""
    p = panel()
    m = p[p["slot"].isin(fs.SLOTS[1:])]
    assert (m["expiry"] > m["trade_date"]).all() and (m["left"] >= 1).all()
    over = p[p["slot"] == fs.SETTLED]
    a = p[p["slot"] == "all"].set_index("trade_date")
    assert len(over) > 20 and (over["expiry"] == over["trade_date"]).all() and set(over["trade_date"]) == set(a.index[a["settle"]])
    # its open interest is in that day's total, and only there: the months and it add up to the book every day
    assert np.allclose(p[p["slot"] != "all"].groupby("trade_date")["oi"].sum(), a["oi"])
    assert (over["stance"] == "no data").all()

    day = over["trade_date"].iloc[-2]
    i = a.index.get_loc(day)
    before, on, after = (fs.board(p, "TEST", d).set_index("slot") for d in a.index[i - 1:i + 2])
    assert list(on.index) == ["all", "near", "next"] and "far" in before.index and "far" in after.index    # lists a session later
    assert before.loc["near", "left"] == 1 and before.loc["near", "expiry"] == day                        # its last morning: still near
    assert on.loc["near", "expiry"] == before.loc["next", "expiry"] == after.loc["near", "expiry"]
    assert on.loc["near", "d_oi"] < 0 or on.loc["near", "day_word"] == "roll"
    assert on.loc["all", "changed"][0] == "the old near month settled today" and "expires today" not in on.loc["near", "changed"]


def test_a_stock_with_no_month_left_has_no_side(panel):
    """INOXWIND left F&O on 29 Dec 2026: its ALL MONTHS row still said LONG with nothing open."""
    p = panel(leave=pd.Timestamp("2024-05-31"))
    a = p[p["slot"] == "all"].set_index("trade_date")
    gone = a["expiry"].isna()
    assert gone.sum() == 1 and gone.iloc[-1] and a["settle"].iloc[-1]
    assert a["stance"].iloc[-1] == "no data" and (a["stance"].iloc[-30:-1] != "no data").all()
    q = fs.lean_frame(p).set_index("trade_date")["q5"]                       # nor a read of the next 1-2 days
    assert q.iloc[-1] == "—" and (q.iloc[-30:-1] != "—").all()


def test_the_far_month_keeps_the_expiry_day_move(panel):
    """No far month is listed on an expiry day; the one that was far until then moved, and its 21-session move must have it."""
    p = panel()
    day = p.loc[p["slot"] == fs.SETTLED, "trade_date"].iloc[-2]
    x = p[p["slot"] == "far"].set_index("trade_date")
    k = x.index[x.index > day][5]
    days = np.sort(p["trade_date"].unique())
    win = days[:list(days).index(np.datetime64(k)) + 1][-fs.MOM_N:]
    nxt = p[p["slot"] == "next"].set_index("trade_date")["ret1"]
    want = sum(x["ret1"].get(d) if d in x.index else nxt[d] for d in win if d not in x.index or np.isfinite(x["ret1"].get(d)))
    assert day in win and x.loc[k, "mom"] == pytest.approx(want)


def test_periodic_open_interest_reads_as_usual(panel):
    p = panel()
    late = p[p["trade_date"] >= p["trade_date"].quantile(0.8)]
    for slot in ("all", "near", "next"):
        x = late[(late["slot"] == slot) & late["oi_ex"].notna()]
        assert len(x) > 20
        # the same OI at the same point of the roll cycle every month = no excess
        assert x["oi_ex"].abs().max() < 0.02, slot
        assert set(x["oi_label"]) <= {"as usual", "—"}


def test_month_window_follows_the_contract_not_the_slot(panel):
    p = panel()
    near = p[(p["slot"] == "near") & (p["age"] >= fs.MOM_N)].iloc[-1]
    # raw change over 21 sessions of THE SAME contract (it was the next month then)
    same = p[(p["slot"] != "all") & (p["expiry"] == near["expiry"])].sort_values("trade_date")
    i = same.index.get_loc(same[same["trade_date"] == near["trade_date"]].index[0])
    want = np.log(same["oi"].iloc[i] / same["oi"].iloc[i - fs.MOM_N])
    assert near["oi_chg"] == pytest.approx(want)


def test_young_month_is_judged_by_its_level(panel):
    p = panel()
    far = p[(p["slot"] == "far") & (p["age"] >= fs.MIN_AGE) & (p["age"] < fs.MOM_N) & p["oi_rel"].notna()]
    assert len(far)
    assert (far["oi_ex"] == far["oi_rel"]).all()
    assert p.loc[(p["slot"] == "far") & (p["age"] < fs.MIN_AGE), "oi_ex"].isna().all()


def test_split_blanks_the_day_and_rescales_open_interest(panel):
    days = pd.bdate_range("2023-01-02", periods=520)
    ex = days[400]
    p = panel(split_on=ex)
    on = p[p["trade_date"] == ex]
    assert on["ret1"].isna().all()                      # old units vs new: no return
    assert on.loc[on["slot"] != "all", "d_oi"].isna().all()
    # rescaled: no fake 'doubling' of positions across the ex-date
    after = p[(p["trade_date"] > ex) & (p["slot"] == "all") & p["oi_ex"].notna()]
    assert after["oi_ex"].abs().max() < 0.05


def test_stance_needs_warmup_and_reads_flat_inside_the_band(panel):
    p = panel()
    a = p[p["slot"] == "all"].sort_values("trade_date")
    assert (a["stance"].iloc[: fs.Z_MIN] == "no data").all()
    live = a[a["stance"] != "no data"]
    assert ((live["stance"] == "flat") == (live["z"].abs() < fs.DEAD)).all()


def test_tenure_counts_runs_and_marks_censored():
    d = pd.bdate_range("2026-01-01", periods=7)
    g = pd.DataFrame({"trade_date": d, "stance": ["long", "long", "flat", "long", "long", "long", "long"],
                      "ret1": [0, 0, 0, 0.01, 0.02, -0.01, 0.01]})
    t = fs._tenure(g)
    assert t["sessions"] == 4 and t["flip"] == d[3] and not t["censored"]
    # return from the session AFTER the flip: 1.02 * 0.99 * 1.01 - 1
    assert t["since"] == pytest.approx(1.02 * 0.99 * 1.01 - 1)
    assert t["worked"] == pytest.approx(t["since"])
    t2 = fs._tenure(g.assign(stance="short"))
    assert t2["censored"] and t2["sessions"] == 7


def test_pressure_words():
    assert fs.press_word(np.nan) == "—"
    assert fs.press_word(0.30) == "near the flip"
    assert fs.press_word(0.55) == "fading"
    assert fs.press_word(0.70) == "holding"
    assert fs.press_word(0.85) == "firm"


def _row(**kw):
    base = dict(left=10, slot="near", age=30, unit=False, settle=False, turn_z=0.0, turn5_z=0.0,
                d_rank=0.5, vol_ratio=1.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_changed_flags():
    assert fs._changed(_row()) == []
    assert fs._changed(_row(turn_z=2.4))[0].startswith("turnover 2.4σ")
    assert "roll week: 3 sessions left" in fs._changed(_row(left=3))
    assert fs._changed(_row(slot="far", age=0))[0] == "listed today"
    assert fs._changed(_row(slot="far", age=1))[0] == "listed 1 session ago"
    # the settling month's OI always "moves more than ever": not a flag on its expiry day
    f = fs._changed(_row(slot="all", left=0, d_rank=1.0, turn_z=3.0))
    assert f[0] == "the old near month settled today" and not any(x.startswith("open interest") for x in f)
    assert any(x.startswith("turnover") for x in f)


def test_pressure_model_never_trains_on_outcomes_after_the_day(panel):
    p = panel()
    a = p[p["slot"] == "all"]
    cal = np.array(sorted(a["trade_date"].unique()))
    day = pd.Timestamp(cal[-30])
    saw = {}
    real = fs.logit_fit

    def spy(X, y, iters=60):
        saw["n"] = len(y)
        return real(X, y, iters)
    fs.logit_fit, old = spy, fs.logit_fit
    try:
        fs.PRESS_MIN_FIT, keep = 10, fs.PRESS_MIN_FIT
        b, n = fs.pressure_model(p, day)
    finally:
        fs.logit_fit, fs.PRESS_MIN_FIT = old, keep
    f = fs.pressure_frame(a)
    cut = cal[np.searchsorted(cal, np.datetime64(day), "right") - 1 - fs.PRESS_H]
    ok = f[(f["trade_date"] <= cut) & f["stance"].isin(["long", "short"])
           & f[["lhead", "slope", "oi_back"]].notna().all(axis=1) & f["surv"].notna()]
    assert n == saw.get("n", n) == len(ok)


def test_rename_is_one_series_and_unrelated_listings_are_not():
    raw = _market(n_days=300)
    days = sorted(raw["trade_date"].unique())
    cut = days[200]
    old = raw[raw["trade_date"] < cut].assign(symbol="OLDCO")
    new = raw[raw["trade_date"] >= cut].assign(symbol="NEWCO")
    # a different company that joins the day after another one leaves: other price, other OI
    gone = raw[raw["trade_date"] < cut].assign(symbol="LEAVER", close_price=lambda d: d["close_price"] * 9)
    came = raw[raw["trade_date"] >= cut].assign(symbol="JOINER", open_interest=lambda d: d["open_interest"] / 40)
    both = pd.concat([old, new, gone, came], ignore_index=True)
    ren = fs._renames(both)
    assert ren == {"OLDCO": "NEWCO"}


def test_weekly_futures_are_dropped():
    d = pd.Timestamp("2023-01-02")
    raw = pd.DataFrame({"symbol": "MIDX", "instrument": "FUTIDX", "trade_date": d,
                        "expiry_date": pd.to_datetime(["2023-01-04", "2023-01-11", "2023-01-25",
                                                       "2023-02-22", "2023-03-29"]),
                        "close_price": 100.0, "contracts": 1.0, "value_lacs": 1.0, "open_interest": 10.0})
    ym = raw["expiry_date"].dt.to_period("M")
    keep = raw[raw["expiry_date"] == raw.groupby([raw["symbol"], ym])["expiry_date"].transform("max")]
    assert list(keep["expiry_date"].dt.day) == [25, 22, 29]


def test_split_keeps_the_files_own_units_for_display(panel):
    days = pd.bdate_range("2023-01-02", periods=520)
    ex = days[400]
    p = panel(split_on=ex)
    before = p[(p["trade_date"] < ex) & (p["slot"] == "near")]
    # rescaled for comparisons, raw for counting contracts in that day's lot
    # factor measured on the ex-date's open months: positions move a little that session
    assert np.allclose(before["oi"], before["oi_raw"] * 2, rtol=0.01)


def test_run_after_a_gap_is_censored():
    d = pd.bdate_range("2026-01-01", periods=5)
    g = pd.DataFrame({"trade_date": d, "stance": ["long", "no data", "short", "short", "short"],
                      "ret1": 0.0})
    t = fs._tenure(g)
    assert t["sessions"] == 3 and t["censored"]


def test_roll_session_gets_no_size_flag():
    f = fs._changed(_row(slot="next", d_rank=0.99, day_word="roll"))
    assert not any(x.startswith("open interest") for x in f)
    assert any(x.startswith("open interest") for x in fs._changed(_row(d_rank=0.99, day_word="long build-up")))


def _cash_file(n_days=520, seed=0):
    """The same company's cash closes (the synthetic futures are spot x a fixed carry)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    spot = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
    r = pd.Series(spot).pct_change().to_numpy()
    return pd.DataFrame({"symbol": "TEST", "trade_date": days, "r": r})


def test_new_entrant_reads_its_cash_history(panel):
    days = pd.bdate_range("2023-01-02", periods=520)
    pre = days[:200]
    bare = panel(drop=pre)
    with_cash = panel(drop=pre, cash=_cash_file())
    for p in (bare, with_cash):
        assert p["trade_date"].min() == days[200]
    a0 = bare[bare["slot"] == "all"].sort_values("trade_date")
    a1 = with_cash[with_cash["slot"] == "all"].sort_values("trade_date")
    # futures only: no stance for the warm-up; with the cash bridge: a stance from the first day
    assert (a0["stance"].head(100) == "no data").all()
    assert (a1["stance"] != "no data").all()
    assert (a1["f_since"] == days[200]).all()
    # the cash share of the trailing year falls, one a session at most, as futures replace it
    n = a1["cash_n"].to_numpy()
    # (200 cash sessions before entry + the entry day, whose contracts are all new)
    assert n[0] == 201 and n[-1] == 0 and (np.diff(n) <= 0).all() and (np.diff(n) >= -1).all()
    # futures returns are the panel's own: the bridge never writes into them
    pd.testing.assert_series_equal(a0["ret1"].reset_index(drop=True), a1["ret1"].reset_index(drop=True))
    # once the year holds no cash the reading is the futures-only one
    late = a1["cash_n"].to_numpy() == 0
    lb = a0["trade_date"].to_numpy() >= a1["trade_date"].to_numpy()[late][0]
    assert np.allclose(a1["z"].to_numpy()[late], a0["z"].to_numpy()[lb], equal_nan=True)


def test_gap_out_of_fno_bridged_for_price_not_positions(panel):
    days = pd.bdate_range("2023-01-02", periods=520)
    gap = days[330:400]
    p = panel(drop=gap, cash=_cash_file())
    a = p[(p["slot"] == "all")].sort_values("trade_date").set_index("trade_date")
    back = a.loc[days[400]:days[410]]
    assert (back["stance"] != "no data").all()            # price read across the gap on cash
    assert back["oi_ex"].isna().all()                     # positions across it are not a 21-session change
    assert (back["f_since"] == days[400]).all()


def _replay_panel(stances, rets, slot="all", expiries=None):
    d = pd.bdate_range("2026-11-02", periods=len(stances))
    return pd.DataFrame({"symbol": "X", "slot": slot, "trade_date": d, "stance": stances, "ret1": rets,
                         "unit": False, "expiry": expiries if expiries is not None else pd.Timestamp("2026-12-29")})


def _said(stance, slot="all"):
    return pd.DataFrame([{"slot": slot, "stance": stance, "pressure": 0.7, "press_word": "holding",
                          "expiry": pd.Timestamp("2026-11-24")}])


def test_replay_measures_from_the_close_to_the_flip():
    st = ["long"] * 6 + ["flat"] * 9
    p = _replay_panel(st, [0.0] + [0.01] * 5 + [-0.02] * 9)
    d0 = p["trade_date"].iloc[0]
    r = fs.replay(p, "X", d0, p["trade_date"].iloc[-1], _said("long")).iloc[0]
    # 5 more long sessions after d0, flat on the 6th: exit at that close, the flip session included
    assert r["flip_n"] == 6 and r["flip_to"] == "flat" and r["flip_date"] == p["trade_date"].iloc[6]
    assert np.isclose(r["hold_ret"], 1.01 ** 5 * 0.98 - 1)
    assert np.isclose(r["best"], 1.01 ** 5 - 1)
    assert r["held10"] is not None and not r["held10"] and r["after"] == 14
    assert np.isclose(r["r10"], 1.01 ** 5 * 0.98 ** 5 - 1)


def test_replay_short_is_signed_and_unfinished_is_unknown():
    p = _replay_panel(["short"] * 6, [0.0, -0.01, -0.01, 0.005, -0.01, np.nan])
    d0 = p["trade_date"].iloc[0]
    r = fs.replay(p, "X", d0, p["trade_date"].iloc[-1], _said("short")).iloc[0]
    assert np.isnan(r["flip_n"]) and r["held10"] is None and np.isnan(r["r10"])
    assert r["hold_sig"] > 0 and r["worst"] <= r["best"] and r["gaps"] == 1   # a missing return = no move


def test_replay_follows_the_slot_through_a_roll():
    e = [pd.Timestamp("2026-11-24")] * 8 + [pd.Timestamp("2026-12-29")] * 4
    p = _replay_panel(["long"] * 12, [0.0] + [0.01] * 11, slot="near", expiries=e)
    d0 = p["trade_date"].iloc[0]
    r = fs.replay(p, "X", d0, p["trade_date"].iloc[-1], _said("long", "near")).iloc[0]
    assert r["expiries"] == [pd.Timestamp("2026-11-24"), pd.Timestamp("2026-12-29")]
    assert np.isclose(r["r_end"], 1.01 ** 11 - 1)


def test_session_on_or_before_snaps_a_weekend():
    p = _replay_panel(["long"] * 10, [0.0] * 10)
    sun = pd.Timestamp("2026-11-08")
    assert fs.session_on_or_before(p, "X", sun) == pd.Timestamp("2026-11-06")
    assert fs.session_on_or_before(p, "X", "2026-10-01") is None


def _lean_panel(rets, oi_rel, stance="long", inst="FUTSTK", sym="X"):
    d = pd.bdate_range("2026-10-01", periods=len(rets))
    return pd.DataFrame({"symbol": sym, "inst": inst, "slot": "all", "trade_date": d, "stance": stance,
                         "ret1": rets, "oi_rel": oi_rel, "oi_raw": 1000.0, "turn": 10.0, "settle": False})


def test_lean_reads_a_bearish_week_against_a_long_trend():
    rets = [0.0] * 5 + [-0.01] * 5 + [0.02, 0.01]
    oi = [0.0] * 5 + [0.02 * k for k in range(1, 6)] + [0.1, 0.1]   # positions growing past their usual path
    lf = fs.lean_frame(_lean_panel(rets, oi))
    r = lf.iloc[9]
    assert r["q5"] == "short build-up" and r["rel"] == "against"
    assert np.isclose(r["r5"], -0.05) and np.isclose(r["oi5"], 0.10)
    assert r["up2"] == 1.0                        # the next two sessions rose
    assert np.isnan(lf.iloc[-1]["up2"]) and np.isnan(lf.iloc[-2]["up2"])   # outcome not on record yet


def test_lean_strength_counts_the_run_and_the_days_about_to_leave():
    # 5 down days then 2 more: on day 9 the read is down for 5 sessions in a row (days 5-9)
    rets = [0.0] * 5 + [-0.03, -0.01, -0.005, -0.005, -0.0] + [-0.01, 0.0, 0.0]
    oi = [0.0] * 5 + [0.04 * k for k in range(1, 9)]      # past the 3% dead zone from day 5
    p = _lean_panel(rets, oi).assign(vol21=0.01)
    lf = fs.lean_frame(p)
    r = lf.iloc[9]
    assert r["side"] == -1 and fs.LEAN_KIND[r["q5"]] == "new shorts"
    assert r["runn"] == 5 and r["run_from"] == lf["trade_date"].iloc[5]
    # the 2 oldest sessions (days 5, 6) hold -4% of the -5% move: most of it leaves the read next
    assert np.isclose(r["drop"], 0.8)
    assert r["held2"] in (0.0, 1.0) and np.isnan(lf.iloc[-1]["held2"])      # outcome not known yet
    # no vol21 (old panel): strength blank, nothing breaks
    assert np.isnan(fs.lean_frame(_lean_panel(rets, oi)).iloc[9]["mag"])


def test_lean_model_trains_only_on_known_outcomes():
    rng = np.random.default_rng(0)
    rets = list(rng.normal(0, 0.01, 900))
    oi = list(np.cumsum(rng.normal(0, 0.03, 900)))
    lf = fs.lean_frame(_lean_panel(rets, oi).assign(vol21=0.01))
    day = lf["trade_date"].iloc[800]
    m = fs.lean_model(lf, day, "FUTSTK")
    lf2 = lf.copy()
    lf2.loc[lf2["trade_date"] > lf["trade_date"].iloc[798], "held2"] = 1.0   # rewrite the future
    m2 = fs.lean_model(lf2, day, "FUTSTK")
    assert m is not None and np.allclose(m[0], m2[0])
    pr = fs.lean_press(lf.iloc[800].to_dict(), m)
    assert np.isnan(pr) or 0 < pr < 1


def test_lean_odds_use_only_outcomes_known_by_the_day():
    rets = list(np.tile([0.01, -0.01], 20))
    oi = list(np.linspace(0, 2, 40))
    lf = fs.lean_frame(_lean_panel(rets, oi))
    day = lf["trade_date"].iloc[20]
    q5, rel = "long build-up", "with"
    lf.loc[:, ["q5", "rel"]] = [q5, rel]
    up, n = fs.lean_odds(lf, day, "FUTSTK", q5, rel)
    known = lf[(lf["trade_date"] <= lf["trade_date"].iloc[18]) & lf["up2"].notna()]
    assert n == len(known) and np.isclose(up, known["up2"].mean())
    # the other book type never mixes in
    assert fs.lean_odds(lf, day, "FUTIDX", q5, rel)[1] == 0



def test_a_re_dated_contract_stays_one_series(monkeypatch):
    raw = _market(n_days=520)
    e = pd.Timestamp(sorted(raw["expiry_date"].unique())[6])
    switch = raw.loc[raw["expiry_date"] == e, "trade_date"].sort_values().iloc[20]
    # NSE moves the expiry while the contract is live (BANKNIFTY 1 Jan 2025: 29 Jan -> 30 Jan)
    early = e - pd.Timedelta(days=1)
    raw.loc[(raw["expiry_date"] == e) & (raw["trade_date"] < switch), "expiry_date"] = early
    monkeypatch.setattr(fs, "query_dataframe", lambda sql, par: raw.copy())
    monkeypatch.setattr(fs, "_renames", lambda r: {})
    r = fs._raw(raw["trade_date"].max())
    # no session lost, and the month is one contract under the date it settled on
    assert r.groupby("trade_date").size().eq(3).all()
    assert set(r["trade_date"]) == set(raw["trade_date"])
    assert (r["expiry_date"] != early).all() and (r["expiry_date"] == e).sum() == (raw["expiry_date"].isin([e, early])).sum()
    monkeypatch.setattr(fs, "_raw", lambda end: r.copy())
    monkeypatch.setattr(fs, "_unit_days", lambda a, b: set())
    monkeypatch.setattr(fs, "_cash", lambda a, b, ren: None)
    p = fs.build_panel(raw["trade_date"].max())
    c = p[(p["slot"] != "all") & (p["expiry"] == e)].sort_values("trade_date").drop_duplicates("trade_date")
    # its return is chained straight through the re-dating session
    assert c.loc[c["trade_date"] == switch, "ret1"].notna().all()
