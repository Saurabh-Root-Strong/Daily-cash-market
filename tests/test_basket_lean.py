"""F&O sectors, 'Next 1-2 days': price of the sector's stock futures sets the side, open interest says who is behind it."""
import numpy as np
import pandas as pd
import pytest

from src.analytics import basket_lean as bl
from src.analytics import cash_lean as cl
from src.dashboard.views import index_performance as ip

DAYS = pd.bdate_range("2025-01-01", periods=400)
DAY = DAYS[-1]


def _lf(books: dict, first: int = 0) -> pd.DataFrame:
    """{symbol: (each of the last 5 sessions' return, 5-session open interest change)}"""
    out = []
    for i, (s, (r, o)) in enumerate(books.items()):
        x = np.random.default_rng(i).normal(0, .01, len(DAYS))
        x[-5:] = r
        out.append(pd.DataFrame(dict(symbol=s, inst="FUTSTK", trade_date=DAYS, ret1=x, oi5=o)).iloc[first:])
    return pd.concat(out, ignore_index=True)


def _read(books, w=None, day=DAY, **k):
    return bl.reads(bl.wide(_lf(books), **k), {"X": w or dict.fromkeys(books, 1.0)}, day)["X"]


@pytest.mark.parametrize("r,oi,word,kind", [
    (.01, .05, "long", "new longs"), (.01, -.05, "long", "shorts closing"), (-.01, .05, "short", "new shorts"),
    (-.01, -.05, "short", "longs closing"), (0.0, .05, "flat", "")])
def test_side_and_who(r, oi, word, kind):
    got = _read({"A": (r, oi), "B": (r, oi)})
    assert (got["word"], got["kind"]) == (word, kind)


def test_steady_positions_do_not_hide_a_fall():
    side = [_read({"A": (-.012, o), "B": (-.012, o)}) for o in (.016, .001, -.016)]
    assert [x["word"] for x in side] == ["short"] * 3
    assert [x["kind"] for x in side] == ["new shorts", "positions steady", "longs closing"]


def test_a_stock_leaving_fno_does_not_turn_the_sector():
    b = {**{s: (.01, .06) for s in "ABCDEFGHIJ"}, "GONE": (.01, -2.9)}
    assert _read(b)["kind"] == "new longs"                 # uncapped: -2.9 outweighs ten stocks at +6%


def test_the_heavier_stock_decides():
    b = {"A": (.01, .05), "B": (-.01, .05)}
    assert _read(b, {"A": .9, "B": .1})["word"] == "long" and _read(b, {"A": .1, "B": .9})["word"] == "short"


def test_not_read_and_side_without_positions():
    b = {"A": (.01, np.nan), "B": (.01, np.nan)}
    assert (_read(b)["word"], _read(b)["kind"]) == ("long", "")                         # no usual path yet
    assert _read({"A": (.01, .05)})["word"] == "no data"                                # one stock is not a sector
    assert _read({"A": (.01, .05), "B": (.01, .05)}, day=DAY + pd.Timedelta(days=1))["word"] == "no data"
    assert bl.reads(None, {"X": {"A": 1., "B": 1.}}, DAY)["X"]["word"] == "no data"


def test_cash_fills_the_time_before_futures_only():
    b = {"A": (.01, .05), "B": (.01, .05)}
    full, late = _lf(b), _lf(b, first=360)                 # 40 sessions of futures: too short alone
    w = {"X": {"A": 1., "B": 1.}}
    assert bl.reads(bl.wide(late), w, DAY)["X"]["word"] == "no data"
    cash = full.rename(columns={"ret1": "r"})[["symbol", "trade_date", "r"]]
    wd = bl.wide(late, cash.assign(r=cash["r"].where(cash["trade_date"] < DAYS[360], -9.0)))
    assert bl.reads(wd, w, DAY)["X"]["word"] == "long" and wd["ret"].iloc[-1].max() < 1
    assert bl.reads(wd, w, DAYS[350])["X"]["word"] == "no data"                         # no futures file that day


def test_a_past_date_never_sees_later_sessions():
    a, d, w = _lf({s: (.01, .05) for s in "ABCDEFGHIJKLMNOPQRST"}), DAYS[-3], {"X": dict.fromkeys("ABC", 1.)}
    late = a.copy()
    late.loc[late["trade_date"] > d, ["ret1", "oi5"]] *= -7
    got = [bl.reads(x, w, d, cl.model(cl.frame(x["ret"]), d)) for x in (bl.wide(a), bl.wide(late))]
    assert got[0]['X']['word'] != 'flat' and np.isfinite(got[0]['X']['press'])
    assert got[0] == got[1]


def test_cells():
    assert ip._next_cell({"word": "short", "kind": "new shorts", "press": .634}) == [
        "F▼ SHORT", "P63% · new shorts"]
    assert ip._next_cell({"word": "short", "press": .634}) == ["F▼ SHORT", "P63%"]
    assert ip._next_cell({"word": "flat", "kind": "", "press": np.nan}) == ["F■ FLAT"]
    assert ip._next_cell({"word": "no data"}) == ip._next_cell(None) == ["F—"]
    assert ip._ticked(["F▼ SHORT", "SEP", "P63%"]) == ["F▼ SHORT", "SEPH", "H63%"]
    col = ip._next_col("x", "", [["F▼ SHORT", "P63%"]], 100)["type_config"]["options"]
    assert [o["label"] for o in col if o["value"] in ("P63%", "H63%")] == ["| 63%", "| 63%"]
