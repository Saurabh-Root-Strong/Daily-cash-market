"""How long the options word has stood, its 2-session pressure, and the joined month-by-month columns."""
import numpy as np
import pandas as pd
import pytest

from src.analytics import options_stance as osn
from src.dashboard.views.futures_analysis import _held_press

DAYS = [pd.Timestamp("2026-12-22") - pd.Timedelta(days=i) for i in range(8)]       # newest first


def _reads(words, b=600.0, s=400.0):
    return {d: w and dict(stance=w, bull5=b, bear5=s, bull1=b / 5, bear1=s / 5) for d, w in zip(DAYS, words)}


def test_run_stops_at_the_first_other_word():
    r = _reads(["bullish"] * 3 + ["balanced"] + ["bullish"] * 4)
    q = osn._tenure(r.get, DAYS, None)
    assert (q["word"], q["n"], q["since"], q["cut"]) == ("bullish", 3, DAYS[2], False)


def test_run_reaching_the_edge_is_marked_older_but_a_new_contract_is_not():
    r = _reads(["bearish"] * 8, 400, 600)
    assert osn._tenure(r.get, DAYS, DAYS[4]) | {"p": 0} == dict(word="bearish", n=5, since=DAYS[4], cut=True, p=0)
    born = _reads(["bearish"] * 4 + [None] * 4, 400, 600)
    q = osn._tenure(born.get, DAYS, None)
    assert q["n"] == 4 and not q["cut"]


def test_no_reading_no_run():
    assert osn._tenure(_reads(["no data"] * 8).get, DAYS, None) == {}
    assert osn._tenure({}.get, DAYS, None) == {}


def test_no_pressure_without_a_side_or_without_the_newest_sessions():
    assert np.isnan(osn._tenure(_reads(["balanced"] * 8).get, DAYS, None)["p"])
    young = _reads(["bullish"] * 2 + [None] * 6)
    assert np.isnan(osn._tenure(young.get, DAYS, None)["p"])
    assert np.isnan(osn.opt_pressure(2022, "bullish", 600, 400, 300, 100))         # no past to fit on yet


def test_pressure_is_symmetric_and_rises_with_the_sessions_that_stay():
    up = osn.opt_pressure(2026, "bullish", 600, 400, 350, 150)
    assert up == pytest.approx(osn.opt_pressure(2026, "bearish", 400, 600, 150, 350))
    assert 0 < osn.opt_pressure(2026, "bullish", 600, 400, 150, 350) < up < 1
    assert osn.opt_pressure(2031, "bullish", 600, 400, 350, 150) == osn.opt_pressure(2027, "bullish", 600, 400, 350, 150)


@pytest.mark.parametrize("held, press, want", [
    ("1 session · since 22 Dec", "64% · fading", "1 session · since 22 Dec | 64%"),
    (">12 sessions · since 01 Dec", "—", ">12 sessions · since 01 Dec"),
    ("2 sessions · since 21 Dec", "— · too few readings yet", "2 sessions · since 21 Dec"),
    ("7 sessions · since 14 Dec · trend is FLAT / not read", "56% still down in 2 sessions · fading · price: next 2 "
     "days rose 51 in 100", "7 sessions · since 14 Dec | 56%"),
    ("no side to compare", "price: next 2 days rose 45 in 100", "—"), ("—", "—", "—")])
def test_held_and_pressure_in_one_cell(held, press, want):
    assert _held_press(held, press) == want
