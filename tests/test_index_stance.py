"""Index Performance buckets: synthetic series, quorum, dated basket, replay."""
from datetime import date

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs


def _panel(n=400, syms=("A", "B", "C", "D", "E"), drift=None, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n)
    rows = []
    for k, s in enumerate(syms):
        mu = (drift or {}).get(s, 0.0)
        r = rng.normal(mu, 0.01, n)
        for slot in ("near", "next"):
            rows.append(pd.DataFrame({"symbol": s, "slot": slot, "trade_date": days, "ret1": r,
                                      "oi_dir": 0, "turn": 10.0}))
    return pd.concat(rows, ignore_index=True)


def test_series_is_equal_weight_mean():
    p = _panel()
    s = xs.bucket_series(p, ("A", "B", "C"), "near", "T")
    d = p[(p.slot == "near") & p.symbol.isin(["A", "B", "C"])].groupby("trade_date")["ret1"].mean()
    assert np.allclose(s.set_index("trade_date")["ret1"], d)
    assert set(s["stance"].unique()) <= {"long", "short", "flat", "no data"}
    # warm-up: no stance before MOM_MIN + Z_MIN readings
    assert (s["stance"].iloc[: fs.Z_MIN] == "no data").all()


def test_quorum_blanks_thin_days():
    p = _panel()
    first = p["trade_date"].min()
    # on day one only A has a return: 1 of 5 < 60% quorum -> no bucket return
    p.loc[(p.trade_date == first) & (p.symbol != "A"), "ret1"] = np.nan
    s = xs.bucket_series(p, ("A", "B", "C", "D", "E"), "near", "T")
    assert np.isnan(s["ret1"].iloc[0]) and np.isfinite(s["ret1"].iloc[1])


def test_trending_bucket_reads_long():
    p = _panel(drift={"A": 0.004, "B": 0.004, "C": 0.004})
    # a fresh up-leg at the end of the record
    last = p["trade_date"] >= p["trade_date"].max() - pd.Timedelta(days=40)
    p.loc[last, "ret1"] += 0.01
    s = xs.bucket_series(p, ("A", "B", "C"), "near", "T")
    assert s["stance"].iloc[-1] == "long"


def test_basket_is_dated_and_has_all():
    before = xs.basket(date(2026, 9, 1))["buckets"]
    after = xs.basket(date(2026, 10, 15))["buckets"]
    assert "TCS" in before["Top 10"] and "SBIN" in after["Top 10"] and "TCS" in after["Next 10"]
    assert "WIPRO" in before["Rest 30"] and "BSE" in after["Rest 30"]
    assert len(after[xs.ALL]) == 50 and set(after[xs.ALL]) == set(after["Top 10"]) | set(after["Next 10"]) | set(after["Rest 30"])
    assert xs.members(date(2026, 10, 15), "Top 10")[0] == after["Top 10"][0]


def test_replay_counts_from_after_d0():
    p = _panel()
    s = xs.bucket_series(p, ("A", "B"), "near", "T")
    days = s["trade_date"]
    d0 = days.iloc[300]
    said = pd.DataFrame([{"bucket": "T", "slot": "near", "stance": s["stance"].iloc[300]}])
    # replay looks the basket up by name: point it at a synthetic one
    orig = xs.basket
    xs.basket = lambda day, sym="NIFTY", split="size": {"buckets": {"T": ("A", "B")}} if split == "size" else {}
    try:
        rep = xs.bucket_replay(p, said, d0, days.iloc[-1]).iloc[0]
    finally:
        xs.basket = orig
    assert rep["after"] == len(days) - 301
    lab = s["stance"].iloc[301:].to_numpy()
    if said["stance"].iloc[0] != "no data":
        assert rep["held10"] == (lab[fs.PRESS_H - 1] == said["stance"].iloc[0])


def test_index_page_is_first():
    import inspect
    from src.dashboard import app
    src = inspect.getsource(app.main)
    assert src.index('"📊 Index Performance"') < src.index('"Sector Performance"')


def test_early_study_covers_every_pressure_word():
    words = {fs.PRESS_FLOOR} | {w for _, w in fs.PRESS_WORDS}
    for k in ("NIFTY", "pooled"):
        assert set(xs.EARLY_STUDY[k]) == words
        assert all(0 <= a <= 1 and 0 <= b <= 1 for a, b in xs.EARLY_STUDY[k].values())
    fl = xs.EARLY_STUDY["flat_then"]
    assert abs(fl["back"] + fl["other"] + fl["direct"] - 1) < 0.02


def test_options_cell_marks_side_against_futures():
    from src.dashboard.views import futures_analysis as fa
    assert fa._opt_cell("bullish", "▲ LONG") == "▲ BULLISH · same side"
    assert fa._opt_cell("bearish", "▲ LONG") == "▼ BEARISH · other side"
    assert fa._opt_cell("bearish", "▼ down") == "▼ BEARISH · same side"      # the 1-2 day row
    assert fa._opt_cell("bullish", "■ FLAT") == "▲ BULLISH"                  # no futures side: no verdict
    assert fa._opt_cell("balanced", "▲ LONG") == "◆ BALANCED"
    assert fa._opt_cell(None, "▲ LONG") == "—"                               # no options month on that expiry


def test_fo_study_failed_bar_and_help_says_so():
    from src.dashboard.views import index_performance as ip
    S = xs.FO_STUDY
    assert max(abs(S["ret5_agree_t"]), abs(S["ret10_agree_t"]), abs(S["held_t"]), abs(S["flat_t"])) < 3
    assert "not a confirmation" in ip._OPT_HELP and "EXPIRY" in ip._OPT_HELP


def test_bank_nifty_owner_split_covers_every_member_once():
    d = date(2026, 12, 21)
    size = xs.basket(d, "BANKNIFTY")
    own = xs.basket(d, "BANKNIFTY", "owner")["buckets"]
    allm = [s for k, v in size["buckets"].items() if not k.startswith("All") for s in v]
    assert set(own) == {xs.PVT, xs.PSU}
    assert sorted(own[xs.PVT] + own[xs.PSU]) == sorted(allm)          # same stocks, each once
    assert set(own[xs.PSU]) == {"SBIN", "BANKBARODA", "CANBK", "PNB", "UNIONBANK"}
    assert "AUBANK" in own[xs.PVT] and "YESBANK" in own[xs.PVT]
    assert xs.owner_unknown(d) == []
    assert xs.basket(d, "NIFTY", "owner") == {}                       # Bank Nifty only
    assert "All 50" in xs.basket(d, "NIFTY")["buckets"]               # size cut unchanged
    assert xs.members(d, xs.PSU, "BANKNIFTY") == own[xs.PSU]          # members() finds either cut
    assert xs.members(d, "Top 2", "BANKNIFTY") == size["buckets"]["Top 2"]
    assert xs.members(d, "nope", "BANKNIFTY") == ()


def test_owner_lists_do_not_overlap_and_unknown_is_flagged(monkeypatch):
    assert not (xs.PSU_BANKS & xs.PVT_BANKS)
    real = xs.basket
    monkeypatch.setattr(xs, "basket", lambda day, sym="NIFTY", split="size":
                        {"buckets": {"Top 2": ("HDFCBANK", "NEWBANK")}} if split == "size" else real(day, sym, split))
    assert xs.owner_unknown(date(2026, 12, 21)) == ["NEWBANK"]
