"""F&O sectors: bucket cut, sticky split, basket meta edge cases, weighted series / options, NSE feed parsing."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analytics import index_stance as xs
from src.analytics import sector_index as si


# ── cut ──────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", range(1, 31))
def test_cut_sizes_valid(n):
    w = sorted(np.random.default_rng(n).uniform(0.5, 30, n), reverse=True)
    s = si.cut(w)
    assert sum(s) == n
    if n >= 2 * si.MIN_BUCKET:
        assert all(k >= si.MIN_BUCKET for k in s)
        assert len(s) == (3 if n >= 3 * si.MIN_BUCKET else 2)
    else:
        assert s == [n]


def test_cut_on_widest_gaps():
    # Nifty IT, 22 Dec 2026: gaps after rank 2 (8.0pp) and rank 4 (3.7pp)
    w = [29.77, 19.83, 11.82, 11.1, 7.38, 6.79, 4.71, 3.57, 2.94, 2.09]
    assert si.cut(w) == [2, 2, 6]


def test_cut_flat_weights_still_valid():
    s = si.cut([5.0] * 9)
    assert sum(s) == 9 and min(s) >= si.MIN_BUCKET


# ── sticky split ─────────────────────────────────────────────────────────────────────────
def _ranked(d):
    return sorted(d.items(), key=lambda x: -x[1])


def test_sticky_keeps_split_on_small_drift():
    w0 = {"A": 30, "B": 25, "C": 12, "D": 11, "E": 6, "F": 5, "G": 4, "H": 3}
    p0, _ = si.best_split(_ranked(w0))
    w1 = dict(w0, C=11.2, D=11.9)                 # C / D swap inside a bucket: same split
    assert si.sticky(p0, _ranked(w1)) == p0


def test_sticky_recuts_when_boundary_crossed():
    w0 = {"A": 30, "B": 25, "C": 12, "D": 11, "E": 6, "F": 5}
    p0, _ = si.best_split(_ranked(w0))
    assert p0[0] == ("A", "B")
    w1 = dict(w0, C=26)                           # C now outweighs B: the old Top no longer separates
    assert si.score(w1, p0) is None
    assert si.sticky(p0, _ranked(w1)) != p0


def test_sticky_recuts_on_new_member():
    w0 = {"A": 30, "B": 25, "C": 12, "D": 11, "E": 6, "F": 5}
    p0, _ = si.best_split(_ranked(w0))
    w1 = dict(w0, G=4)
    assert {s for p in si.sticky(p0, _ranked(w1)) for s in p} == set(w1)


def test_sticky_recuts_when_much_worse_than_best():
    # valid and still separating, but its gaps (0.1 + 0.2) are far under half the best split's (after B, after D)
    w = {"A": 30, "B": 29, "C": 12, "D": 11.9, "E": 6, "F": 5.9, "G": 5.7, "H": 5.6}
    weak = (("A", "B", "C"), ("D", "E", "F"), ("G", "H"))
    assert si.score(w, weak) == pytest.approx(0.3)
    assert si.sticky(weak, _ranked(w)) == si.best_split(_ranked(w))[0] != weak


def test_fno_on_is_point_in_time(monkeypatch):
    from src.analytics import futures_stance as fs
    d = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02"])
    p = pd.DataFrame({"slot": "near", "trade_date": d, "symbol": pd.Categorical(["A", "A", "B"])})
    monkeypatch.setattr(fs, "get_panel", lambda end=None: p)
    si._fno_map.cache_clear()
    try:
        got = [si._fno_cached("2026-01-02", pd.Timestamp(x)) for x in ("2025-12-31", "2026-01-01", "2026-01-04")]
    finally:
        si._fno_map.cache_clear()
    assert got == [frozenset(), {"A"}, {"A", "B"}]


# ── meta ─────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def sector_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "_DIR", tmp_path)
    monkeypatch.setattr(si, "_latest", lambda: date(2026, 12, 22))
    monkeypatch.setattr(si, "_renames", lambda: {"OLDCO": "NEWCO"})
    for f in (si._read, si._history):
        f.cache_clear()
    yield tmp_path
    for f in (si._read, si._history):
        f.cache_clear()


def _file(d, code, day, w):
    (d / f"weights_{code}_{day:%Y%m%d}.json").write_text(json.dumps({"day": day.isoformat(), "w": w}))


W = {"A": 30.0, "B": 25.0, "C": 12.0, "D": 11.0, "E": 8.0, "F": 6.0, "OLDCO": 5.0, "X": 3.0}


def test_meta_buckets_cap_and_left_out(sector_dir, monkeypatch):
    _file(sector_dir, "S_IT", date(2026, 12, 22), W)
    monkeypatch.setattr(si, "fno_on", lambda d: frozenset({"A", "B", "C", "D", "E", "F", "NEWCO"}))
    m = si.meta("S_IT", date(2026, 12, 22))
    assert not m.get("error") and not m["backfilled"]
    allm = m["buckets"][si.all_label(m)]
    assert set(allm) == {"A", "B", "C", "D", "E", "F", "NEWCO"}      # renamed name kept, X (no futures) out
    assert m["missing_heavy"] == ["X"] and m["coverage"] == pytest.approx(97.0)
    assert m["cap"][si.all_label(m)]["A"] == 30.0
    parts = [v for k, v in m["buckets"].items() if not k.startswith("All")]
    assert sum(len(p) for p in parts) == 7 and min(len(p) for p in parts) >= 2


def test_meta_too_few_fno(sector_dir, monkeypatch):
    _file(sector_dir, "S_IT", date(2026, 12, 22), W)
    monkeypatch.setattr(si, "fno_on", lambda d: frozenset({"A", "B", "C"}))
    m = si.meta("S_IT", date(2026, 12, 22))
    assert m["buckets"] == {} and "only 3" in m["error"]


def test_meta_backfilled_before_first_file(sector_dir, monkeypatch):
    _file(sector_dir, "S_IT", date(2026, 12, 22), W)
    monkeypatch.setattr(si, "fno_on", lambda d: frozenset(W))
    m = si.meta("S_IT", date(2025, 3, 12))
    assert m["backfilled"] and m["buckets"]


def test_meta_no_file_and_bad_file(sector_dir, monkeypatch):
    monkeypatch.setattr(si, "fno_on", lambda d: frozenset(W))
    assert "no NSE weights file" in si.meta("S_IT", date(2026, 12, 22))["error"]
    _file(sector_dir, "S_IT", date(2026, 12, 22), {"A": 10.0, "B": 5.0})   # sums to 15: rejected
    assert si.meta("S_IT", date(2026, 12, 22))["buckets"] == {}


def test_meta_unknown_code():
    assert si.meta("NIFTY", date(2026, 12, 22)) == {}


# ── weighted series / options ────────────────────────────────────────────────────────────
def _panel():
    days = pd.bdate_range("2025-01-01", periods=300)
    rng = np.random.default_rng(0)
    rows = []
    for s in ("A", "B", "C"):
        r = rng.normal(0, 0.01, len(days))
        for d, x in zip(days, r):
            rows.append({"symbol": s, "slot": "near", "trade_date": d, "ret1": x, "oi_dir": 0.0, "turn": 1.0})
    return pd.DataFrame(rows)


def test_weighted_equal_weights_match_unweighted():
    p = _panel()
    a = xs.bucket_series(p, ("A", "B", "C"), "near", "x")
    b = xs.bucket_series(p, ("A", "B", "C"), "near", "x", {"A": 1.0, "B": 1.0, "C": 1.0})
    np.testing.assert_allclose(a["ret1"], b["ret1"])
    assert (a["stance"] == b["stance"]).all()


def test_weighted_needs_weight_quorum():
    p = _panel()
    p.loc[(p["symbol"] == "A") & (p["trade_date"] == p["trade_date"].max()), "ret1"] = np.nan
    s = xs.bucket_series(p, ("A", "B", "C"), "near", "x", {"A": 80.0, "B": 10.0, "C": 10.0})
    assert np.isnan(s["ret1"].iloc[-1])                       # 2 of 3 names, but only 20% of the weight
    e = xs.bucket_series(p, ("A", "B", "C"), "near", "x")
    assert np.isfinite(e["ret1"].iloc[-1])                    # equal weight: 2 of 3 >= 60%


def test_bucket_options_weighted():
    e = date(2026, 12, 29)
    pos = {("A", e): {"stance": "bullish", "flow5": 0.5}, ("B", e): {"stance": "bearish", "flow5": -0.3},
           ("C", e): {"stance": "bearish", "flow5": -0.3}}
    assert xs.bucket_options(pos, ("A", "B", "C"), e)["word"] == "balanced"           # mean -0.03
    assert xs.bucket_options(pos, ("A", "B", "C"), e, {"A": 80, "B": 10, "C": 10})["word"] == "bullish"
    pos.pop(("A", e))                                          # the 80% name unread: 2 of 3 names is not enough
    assert xs.bucket_options(pos, ("A", "B", "C"), e, {"A": 80, "B": 10, "C": 10})["word"] == "quiet"


# ── NSE feed parsing ─────────────────────────────────────────────────────────────────────
def test_fetch_live_reads_cmsymbol(tmp_path, monkeypatch):
    import requests
    from src.analytics import index_weights as iw

    class R:
        def __init__(self, j): self._j = j
        def json(self): return self._j

    class S:
        headers = {}
        def get(self, url, timeout=None):
            if "getConstituents" in url:
                return R({"data": [{"cmSymbol": "INFY", "weightage": 60.0}, {"cmSymbol": "TCS", "weightage": 40.0}]})
            return R({})

    monkeypatch.setattr(requests, "Session", S)
    monkeypatch.setattr(iw, "SNAP_DIR", tmp_path)
    f = iw.fetch_live("S_IT")
    assert f is not None
    assert json.loads(f.read_text())["w"] == {"INFY": 60.0, "TCS": 40.0}


def test_sector_rows_run_long_to_short_futures_first_then_options():
    from src.dashboard.views.index_performance import _fo_tags, _sector_order
    L, F, S = "▲ LONG", "■ FLAT", "▼ SHORT"
    near = [(S, L), (L, S), (F, S), (L, F), (L, "· QUIET"), (L, L), (F, L), (S, S), (L, L)]
    rows = pd.DataFrame({"Near futures | options": [_fo_tags(*x) for x in near],
                         "Next futures | options": [_fo_tags(L, L)] * 9})
    got = _sector_order(rows, [.5, .5, np.nan, .5, .5, .6, np.nan, .5, .9])
    assert [near[i] for i in got] == [(L, L), (L, L), (L, F), (L, S), (L, "· QUIET"), (F, L), (F, S), (S, L), (S, S)]
    assert got[:2] == [8, 5]                                   # same words: higher pressure first
    rows.at[8, "Next futures | options"] = _fo_tags(L, S)
    assert _sector_order(rows, [.5] * 9)[:2] == [5, 8]         # then the next month's pair


def test_lines_part_the_near_futures_sides(monkeypatch):
    from src.dashboard.views import index_performance as ip
    drawn = []
    monkeypatch.setattr(ip, "_draw", lambda *a, **k: None)
    monkeypatch.setattr(ip.st, "html", lambda x, **k: drawn.append(x.count("height:2px")))
    L, F, S = "▲ LONG", "■ FLAT", "▼ SHORT"

    def rows(*near):
        return pd.DataFrame({"Near futures | options": [ip._fo_tags(x, L) for x in near]})
    ip._sector_draw(rows(L, L, F, S, S, "settles today", "—"))
    assert drawn == [3]                                        # the rows without a side are one group
    ip._sector_draw(rows(S, S))                                # one side only (a piece under an open sector)
    assert drawn == [3]
