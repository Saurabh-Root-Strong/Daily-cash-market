"""Support | resistance levels: the user's rule, and the cases where there must be none."""
import pandas as pd

from src.analytics import index_levels as il

D = pd.bdate_range("2026-01-01", periods=30)
E1, E2 = pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-28")


def _fut(closes, chg, oi=100_000, expiry=E1):
    n = len(closes)
    return pd.DataFrame({"trade_date": D[:n], "expiry": expiry, "high": closes, "low": closes, "close": closes,
                         "oi": oi, "chg": chg}).astype({"high": float, "low": float, "close": float})


def _opt(rows, expiry=E1):
    return pd.DataFrame(rows, columns=["K", "side", "oi"]).assign(expiry=expiry)


def test_biggest_addition_then_price_decides_the_side():
    chg = [10, 900, 20]
    assert il.futures_build(_fut([100, 110, 100], chg), 100)["side"] == "short"
    assert il.futures_build(_fut([100, 90, 100], chg), 100)["side"] == "long"
    assert il.futures_build(_fut([25000, 25020, 25000], chg), 25000)["side"] == "flat"      # 20 points


def test_no_futures_level_without_an_addition_or_open_interest():
    assert il.futures_build(_fut([100, 101], [-5, -9]), 100) is None
    assert il.futures_build(_fut([100, 101], [5, 9], oi=0), 100) is None


def test_untraded_day_uses_the_close_and_level_is_in_index_points():
    f = _fut([100, 110, 105], [1, 50, 1])
    f.loc[1, ["high", "low"]] = 0
    b = il.futures_build(f, 100)
    assert b["price"] == 110 and abs(b["level"] - 100 * 110 / 105) < 1e-9


def test_walls_are_the_most_held_strikes_not_yet_passed():
    o = _opt([(90, "CE", 9e6), (110, "CE", 5000), (120, "CE", 9000), (110, "PE", 9e6), (80, "PE", 7000), (90, "PE", 3000)])
    r = il.pick(o, None, 100)
    assert (r["sup"]["opt"], r["res"]["opt"]) == (80, 120)
    assert il.text(r) == "80 | 120"
    near = il.pick(o, None, 100, reach=0.12)
    assert (near["sup"]["opt"], near["res"]["opt"]) == (90, 110)


def test_strike_at_the_index_and_thin_strikes_are_not_levels():
    o = _opt([(25010, "CE", 9e6), (25500, "CE", 6400), (24500, "PE", 6500)])
    r = il.pick(o, None, 25000, lot=65)
    assert r["res"]["opt"] is None and r["sup"]["opt"] == 24500
    assert il.text(r) == "24,500 | —"


def test_futures_level_only_in_front_of_the_strike():
    o = _opt([(120, "CE", 9000), (80, "PE", 9000)])
    b = dict(side="short", size=5000.0, level=108.0)
    assert il.text(il.pick(o, b, 100)) == "80 | 108"
    assert il.pick(o, b, 100)["res"]["opt"] == 120                                       # kept for the workings
    assert il.text(il.pick(o, {**b, "level": 130.0}, 100)) == "80 | 120"
    assert il.pick(o, {**b, "level": 130.0}, 100)["res"]["fut"] is None                   # behind it
    assert il.pick(o, {**b, "level": 119.9}, 100)["res"]["fut"] is None                   # the same place
    assert il.pick(o, {**b, "side": "flat"}, 100)["res"]["fut"] is None
    assert il.pick(o, b, 100, lot=65)["res"]["fut"] is None                               # too thin


def test_tie_goes_to_the_nearer_strike():
    assert il.pick(_opt([(110, "CE", 500), (120, "CE", 500)]), None, 100)["res"]["opt"] == 110


def test_roll_cancels_in_the_book():
    a, b = _fut([100, 100, 100], [0, 40, -900]), _fut([100, 100, 100], [0, 0, 900], expiry=E2)
    ix = pd.DataFrame({"high": 100.0, "low": 100.0, "close": 100.0}, index=D[:3])
    got = il.book_build(pd.concat([a, b]), ix, 5)
    assert got["day"] == D[1] and got["add"] == 40


def test_rows_skip_the_settling_contract_and_need_the_index_close():
    f = pd.concat([_fut([100] * 30, 5, expiry=D[29]), _fut([100] * 30, 5, expiry=E2)])
    o = pd.concat([_opt([(110, "CE", 9000)], D[29]), _opt([(120, "CE", 800)], E2)])
    ix = pd.DataFrame({"high": 100.0, "low": 100.0, "close": 100.0}, index=D)
    r = il.rows(D[29], f, o, ix)
    assert set(r) == {E2, "short", "all"} and r["all"]["res"]["opt"] == 120
    assert il.rows(D[29], f, o, ix.iloc[:-1]) == {}


def test_nothing_reads_as_a_dash():
    assert il.text(None) == il.text({}) == "—"
    assert il.text(il.pick(_opt([]), None, 100)) == "—"
