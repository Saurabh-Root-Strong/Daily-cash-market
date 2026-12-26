"""Sector Performance's 'Delivery stance': the side of the last 10 sessions' delivered money."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import delivery_stance as ds
from src.dashboard.views import sector_stance_board as sb

DAYS = pd.bdate_range("2024-01-01", periods=500)


def _raw(up=1.0, down=1.0, last=None, n=500, seed=0):
    """One stock; delivered rupees `up` on rising days and `down` on falling ones over the last 10 sessions."""
    r = np.random.default_rng(seed).normal(0, .01, n)
    if last is not None:
        r[-10:] = last
    d = np.full(n, 50.0)
    d[-10:] = 50 * np.where(r[-10:] > 0, up, down)
    a = lambda v: v.astype("float32")[:, None]                            # noqa: E731
    return a(r), a(np.full(n, 100.0)), a(d)


def _read(*raw, day=DAYS[-1]):
    x = pd.DataFrame(ds.daily(*raw), index=DAYS[-len(raw[0]):], columns=["A"])
    return ds.reads(ds.frame(x), day, None)["A"]["word"]


MIX = [.01, -.01] * 5                                                    # price goes nowhere


@pytest.mark.parametrize("up,down,word", [(1.8, .3, "long"), (.3, 1.8, "short"), (1, 1, "flat")])
def test_delivery_picks_the_side_when_price_does_not(up, down, word):
    assert _read(*_raw(up, down, MIX)) == word


def test_a_rise_on_little_delivery_is_weaker():
    z = lambda k: ds.frame(pd.DataFrame(ds.daily(*_raw(k, k, [.01] * 10)), index=DAYS))["z"].iloc[-1, 0]   # noqa: E731
    assert z(1.5) > z(1) > z(.2) > 0


def test_usual_amount_is_known_before_the_day():
    r, t, d = _raw()
    a = ds.daily(r, t, d)
    d2 = d.copy()
    d2[-1] *= 3
    b = ds.daily(r, t, d2)
    assert np.allclose(a[:-1], b[:-1], equal_nan=True) and abs(b[-1, 0]) > 1.5 * abs(a[-1, 0])


def test_nothing_after_the_day_changes_it():
    x = pd.DataFrame(ds.daily(*_raw(seed=3)), index=DAYS)
    f, g = ds.frame(x), ds.frame(x.iloc[:400])
    assert f["side"].iloc[399].equals(g["side"].iloc[399]) and f["z"].iloc[399].equals(g["z"].iloc[399])


def test_no_delivery_figure_today_is_not_read():
    r, t, d = _raw()
    d[-1] = 0                                                            # the evening file is not in yet
    assert _read(r, t, d) == "no data"
    d[-1] = np.nan
    assert _read(r, t, d) == "no data"


def test_new_listing_is_not_read():
    raw = _raw(n=120)
    assert _read(*raw) == "no data"


def test_one_block_day_is_capped():
    r, t, d = _raw()
    t[-1] = 1e6
    assert abs(ds.daily(r, t, d)[-1, 0]) <= ds.AMOUNT_MAX


def test_basket_needs_enough_of_its_weight():
    x = np.array([[1.0, np.nan], [1.0, -1.0]])
    g = np.array(["S", "S"])
    assert np.isnan(ds.basket(x, np.array([[.3, .7]] * 2), g, DAYS[:2])["S"].iloc[0])
    assert ds.basket(x, np.array([[.6, .4]] * 2), g, DAYS[:2])["S"].iloc[0] == 1        # a big new listing is left out
    b = ds.basket(x, np.array([[.8, .2]] * 2), g, DAYS[:2])["S"]
    assert b.iloc[0] == 1 and abs(b.iloc[1] - .6) < 1e-9
    assert np.isnan(ds.basket(x, np.zeros((2, 2)), g, DAYS[:2])["S"].iloc[1])


def test_model_learns_only_from_known_outcomes():
    x = pd.DataFrame(np.random.default_rng(1).normal(0, 1, (500, 12)), index=DAYS)
    y = x.copy()
    y.iloc[401:] = 9.0
    a, b = (ds.model(ds.frame(v), DAYS[400]) for v in (x, y))
    assert a is not None and np.isfinite(a[:4]).all() and np.allclose(a, b, equal_nan=True)


def test_column_sits_before_since_the_flip_and_never_breaks_the_page(monkeypatch):
    monkeypatch.setattr(sb, "cached_sector_stance_latest", lambda: date(2026, 12, 24))
    monkeypatch.setattr(sb, "cached_cash_next", lambda *a: {})
    monkeypatch.setattr(sb, "cached_delivery_stance", lambda *a: {"IT": {"word": "long", "press": .72}})
    t = pd.DataFrame({"sector": ["IT", "Banking"]})
    got = sb._with_next(t, "sector", date(2026, 12, 24))["_dlv"].tolist()
    assert got == [["F▲ LONG", "P72%"], ["F—"]]
    monkeypatch.setattr(sb, "cached_delivery_stance", lambda *a: 1 / 0)
    assert sb._with_next(t, "sector", date(2026, 12, 24))["_dlv"].tolist() == [["F—"], ["F—"]]
    assert all(sb.DLV in h for h in (sb._HELP, sb._SUB_HELP, sb._STK_HELP))


def test_fixed_basket_weights_quorum_and_unknown_member():
    x = pd.DataFrame({"A": [1.0, 1.0], "B": [-1.0, np.nan], "C": [np.nan, np.nan]}, index=DAYS[:2])
    assert ds.fixed_basket(x, {"A": 1, "B": 1}).tolist() == [0.0, 1.0]
    assert np.isnan(ds.fixed_basket(x, {"A": .3, "C": .7})).all()                       # under the quorum
    assert np.isnan(ds.fixed_basket(x, {"A": .3, "GONE": .7})).all()                    # unknown name still weighs
    assert ds.fixed_basket(x, {"A": .6, "GONE": .4}).tolist() == [1.0, 1.0]
    assert np.isnan(ds.fixed_basket(x, {})).all() and np.isnan(ds.fixed_basket(x, {"GONE": 1})).all()


def test_index_performance_delivery_never_breaks_the_page(monkeypatch):
    ip, day = sb.ip, date(2026, 12, 24)
    monkeypatch.setattr(ip, "cached_sector_stance_latest", lambda: day)
    monkeypatch.setattr(ip, "cached_delivery_lists", lambda *a: {"All 50": {"word": "short", "press": .6}})
    got, note = ip._delivery(day, {"All 50": {"A": 1.0}, "Top 10": {"A": 1.0}})
    assert got == {"All 50": ["F▼ SHORT", "P60%"], "Top 10": ["F—"]} and note is None
    got, note = ip._delivery(date(2026, 12, 26), {"All 50": {"A": 1.0}})                # futures file in, cash file not
    assert got == {"All 50": ["F—"]} and "24" not in note and "not loaded" in note
    monkeypatch.setattr(ip, "cached_delivery_lists", lambda *a: {})
    assert "no cash session" in ip._delivery(day, {"All 50": {"A": 1.0}})[1]
    monkeypatch.setattr(ip, "cached_delivery_lists", lambda *a: 1 / 0)
    got, note = ip._delivery(day, {"All 50": {"A": 1.0}})
    assert got == {"All 50": ["F—"]} and "ZeroDivisionError" in note


def test_index_performance_help_has_the_column_before_since_the_flip():
    ip = sb.ip
    assert all(ip.DLV in h for h in (ip._HELP, ip._OWN_HELP, ip._STK_HELP, ip._SEC_BHELP, ip._SEC_HELP))
    t = pd.DataFrame({"Stance": ["x"], "Since the flip": [1.0], "Pressure": [2]})
    ip._put_delivery(t, [["F—"]])
    assert list(t) == ["Stance", ip.DLV, "Since the flip", "Pressure"]
    t = pd.DataFrame({"Stance": ["x"], "Stocks (near)": ["y"], "Since the flip": [1.0]})
    ip._put_delivery(t, [["F—"]])
    assert list(t) == ["Stance", ip.DLV, "Stocks (near)", "Since the flip"]


def test_percentage_is_right_on_each_side_not_only_on_average():
    x = pd.DataFrame(np.random.default_rng(2).normal(.35, 1, (500, 60)), index=DAYS)      # a rising market
    f = ds.frame(x)
    c = ds.model(f, DAYS[-1])
    p, y, s = pd.DataFrame(ds.press(f["head"], f["keep"], f["side"], c)).to_numpy(), f["held"].to_numpy(), f["side"].to_numpy()
    for side in (1, -1):
        m = np.isfinite(p) & np.isfinite(y) & (s == side)
        assert m.sum() > 500 and abs(p[m].mean() - y[m].mean()) < .03


def test_packed_readings_give_the_same_fit_and_stop_at_the_day():
    f = ds.frame(pd.DataFrame(np.random.default_rng(3).normal(0, 1, (500, 12)), index=DAYS))
    t = ds.teach(f)
    assert np.allclose(ds.model(t, DAYS[400]), ds.model({k: v.iloc[:401] for k, v in f.items()}, DAYS[400]), atol=1e-4, equal_nan=True)
    assert ds.model(t, DAYS[130]) is None and ds.model(t, DAYS[0] - pd.Timedelta(days=9)) is None


def test_late_delivery_file_drops_the_kept_tables(monkeypatch):
    from src.analytics import sector_stance as sst
    from src.dashboard.cache import queries as q
    hits, now = [], ["a"]
    monkeypatch.setattr(sst, "latest_session", lambda: date(2026, 12, 24))
    monkeypatch.setattr(sst, "file_stamp", lambda d: now[0])
    monkeypatch.setattr(q, "_CASH_SEEN", {})
    for n in ("cached_sector_stance_panel", "cached_delivery_frames"):
        monkeypatch.setattr(getattr(q, n), "clear", lambda n=n: hits.append(n))
    go = q.cached_sector_stance_latest.__wrapped__
    go(), go()
    assert hits == []
    now[0] = "b"                                                          # delivery loaded after the prices
    go(), go()
    assert hits == ["cached_sector_stance_panel", "cached_delivery_frames"]


def test_whole_day_without_delivery_says_so(monkeypatch):
    ip, day = sb.ip, date(2026, 12, 24)
    monkeypatch.setattr(ip, "cached_sector_stance_latest", lambda: day)
    monkeypatch.setattr(ip, "cached_delivery_lists", lambda *a: {"a": {"word": "no data"}, "b": {"word": "no data"}})
    got, note = ip._delivery(day, {"a": {"A": 1.0}, "b": {"B": 1.0}})
    assert got["a"] == ["F—"] and "delivery file" in note


def test_missed_delivery_file_is_fetched_again(monkeypatch):
    from src.ingestion import orchestrator as o
    days, done = [date(2026, 12, 23), date(2026, 12, 24)], []

    class Repo:
        get_dates_present = get_distinct_dates = lambda self, *_: set(days)
        query = lambda self, *a: pd.DataFrame({"trade_date": [pd.Timestamp(days[1])]})     # noqa: E731
        update_delivery_data = lambda self, df: done.append(df["d"].iloc[0])               # noqa: E731

    class Fetch:
        def __init__(self, client): pass
        fetch = lambda self, d: pd.DataFrame({"d": [d]})                                   # noqa: E731
    monkeypatch.setattr(o, "_weekdays_back", lambda n: days)
    monkeypatch.setattr(o, "DeliveryFetcher", Fetch)
    monkeypatch.setattr(o.time, "sleep", lambda s: None)
    o._fill_supplementary_gaps(None, Repo())
    assert done == [days[1]]


def test_flat_has_its_own_percentage_and_leaves_long_and_short_alone():
    f = ds.frame(pd.DataFrame(np.random.default_rng(4).normal(0, 1, (500, 80)), index=DAYS))
    c = ds.model(f, DAYS[-1])
    flat, y = (f["side"] == 0).to_numpy(), f["held"].to_numpy()
    p = ds.press(f["head"], f["keep"], f["side"], c)
    m = flat & np.isfinite(p) & np.isfinite(y)
    assert m.sum() > 1000 and abs(p[m].mean() - y[m].mean()) < .02
    assert ds.press(.02, .05, 0, c) > ds.press(.24, 1.5, 0, c)                # settled in the middle lasts longer
    few = np.r_[c[:4], [np.nan] * 3]                                          # too few FLAT readings yet
    assert np.isnan(ds.press(.02, .05, 0, few)) and ds.press(1., 1., 1, few) == ds.press(1., 1., 1, c)
    got = [r for r in ds.reads(f, DAYS[-1], c).values() if r["word"] == "flat"]
    assert got and all(0 < r["press"] < 1 for r in got)
    assert sb.ip._next_cell({"word": "flat", "press": .31}) == ["F■ FLAT", "P31%"]
