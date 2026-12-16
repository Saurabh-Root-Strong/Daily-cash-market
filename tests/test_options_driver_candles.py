"""Options Analysis per-strike panels, Candles mode: one candle per session per strike, open =
previous session's calls − puts level, close = this one, no wicks (EOD = one OI figure)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.dashboard.views.options_analysis import _DRV_DOJI, _drv_candles, _signed


def _nd(rows):
    d = pd.DataFrame(rows, columns=["K", "x", "x0", "y0", "level", "effect"])
    return d


def test_open_is_previous_close_and_body_spans_it():
    c = _drv_candles(_nd([(25700, 0, -1, 0.0, -30000.0, "helps it UP"),
                          (25700, 1, 0, -30000.0, -10000.0, "pushes it DOWN")]))
    assert list(c["b_lo"]) == [-30000.0, -30000.0]
    assert list(c["b_hi"]) == [0.0, -10000.0]
    assert c["cand"].all()
    assert list(c["ohlc"]) == ["0 → −30k", "−30k → −10k"]
    assert np.allclose(c["xb"] - c["xa"], 0.68)


def test_flat_session_keeps_a_visible_body_on_its_own_strikes_scale():
    c = _drv_candles(_nd([(100, 0, -1, 0.0, 50000.0, "helps it UP"),
                          (100, 1, 0, 50000.0, 50000.0, "small move"),
                          (200, 0, -1, 0.0, 10.0, "helps it UP"),
                          (200, 1, 0, 10.0, 10.0, "small move")]))
    flat = c[c["x"] == 1].set_index("K")
    # thickness follows each strike's own range, never another panel's
    assert np.isclose(flat.at[100, "b_hi"] - flat.at[100, "b_lo"], 50000 * _DRV_DOJI)
    assert np.isclose(flat.at[200, "b_hi"] - flat.at[200, "b_lo"], 10 * _DRV_DOJI)
    assert (flat["b_lo"] < flat["level"]).all() and (flat["b_hi"] > flat["level"]).all()


def test_all_zero_strike_does_not_divide_by_zero():
    c = _drv_candles(_nd([(300, 0, -1, 0.0, 0.0, "small move")]))
    assert np.isfinite(c[["b_lo", "b_hi"]].to_numpy()).all()
    assert c.at[0, "b_hi"] > c.at[0, "b_lo"]


def test_session_after_an_archive_hole_gets_no_candle():
    c = _drv_candles(_nd([(400, 0, -1, 0.0, 5000.0, "helps it UP"),
                          (400, 3, 0, 5000.0, 9000.0, "gap")]))
    assert list(c["cand"]) == [True, False]


def _board(n=12, missing=(), cycle=8):
    ds = list(pd.bdate_range("2026-11-16", periods=n))
    have = [d for i, d in enumerate(ds) if i not in missing]
    return dict(chain=pd.DataFrame({"trade_date": have}), missing=[ds[i] for i in missing],
                day=ds[-1].date(), cycle_start=ds[cycle]), ds


def test_span_days_last_n_cycle_and_holes():
    from src.dashboard.views.options_analysis import _span_days
    b, ds = _board(missing=(10,))
    assert _span_days(b, 5) == ds[-5:]                  # the missing file stays a session (shown as a gap)
    assert _span_days(b, "cycle") == ds[8:]
    assert _span_days(b, 40) == ds                      # young contract: all it has
    b["cycle_start"] = ds[-1] + pd.Timedelta(days=3)    # odd cycle start: never empty
    assert _span_days(b, "cycle") == ds[-1:]


def test_price_from_summary_with_substitutes_named():
    from src.dashboard.views.options_analysis import _drv_price
    ds = list(pd.bdate_range("2026-12-01", periods=4))
    sm = pd.DataFrame({"trade_date": ds, "spot": [25000.0, np.nan, 25100.0, 0.0],
                       "spot_src": ["index", "index", "options", "index"]})
    px, note = _drv_price({"summary": sm}, ds[:3])
    assert px == {ds[0]: 25000.0, ds[2]: 25100.0}           # NaN and 0 dropped, outside window dropped
    assert note.startswith("the options' own level") and f"{ds[2]:%d %b}" in note
    assert _drv_price({"summary": pd.DataFrame()}, ds) == ({}, "")


def test_every_panel_gets_the_whole_price_line():
    from src.dashboard.views.options_analysis import _drv_with_price_rows
    ds = list(pd.bdate_range("2026-12-01", periods=3))
    pos = {d: i for i, d in enumerate(ds)}
    nd = pd.DataFrame({"K": [100.0, 100.0, 100.0, 200.0], "strike": ["100", "100", "100", "200"],
                       "trade_date": [ds[0], ds[1], ds[2], ds[2]], "x": [0, 1, 2, 2],
                       "level": [1.0, 2.0, 3.0, 5.0], "lab": ["", "", "", "CW+ 1k"]})
    px = {d: 25000.0 + i for i, d in enumerate(ds)}
    nd["ix"] = nd["trade_date"].map(px)
    out = _drv_with_price_rows(nd, px, pos, ["a", "b", "c"])
    k200 = out[out["K"] == 200.0].sort_values("x")
    assert list(k200["x"]) == [0, 1, 2] and list(k200["ix"]) == [25000.0, 25001.0, 25002.0]
    added = k200[k200["level"].isna()]
    # price-only rows carry no OI and pass no label / candle filter
    assert len(added) == 2 and (added["lab"] == "").all() and (~added["cand"].astype(bool)).all()
    assert len(out[out["K"] == 100.0]) == 3                   # nothing added where the strike has a row
    assert _drv_with_price_rows(nd, {}, pos, ["a", "b", "c"]) is nd


def test_signed():
    assert _signed(-123456) == "−1.2L" and _signed(2500) == "+2k" and _signed(0) == "0"
