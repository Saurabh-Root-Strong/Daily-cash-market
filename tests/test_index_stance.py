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


def test_stock_options_cell_marks_side_settles_and_waits():
    from src.dashboard.views import index_performance as ip
    d, e = date(2026, 12, 21), date(2026, 12, 29)
    opts = {"_day": d, ("SBIN", e): {"stance": "bearish"}}
    assert ip._opt_word(None, "SBIN", e, "▼ SHORT") == "…"                       # not read yet
    assert ip._opt_word(opts, "SBIN", e, "▼ SHORT") == "▼ SHORT"
    assert ip._opt_word(opts, "PNB", d, "■ FLAT") == "— settles today"
    assert ip._opt_word(opts, "PNB", e, "■ FLAT") == "—"                         # no options read
    assert ip._opt_word(opts, "PNB", None, "■ FLAT") == "—"


def test_futures_options_cell_colour_says_agreement():
    from src.dashboard.views import index_performance as ip
    t = ip._fo_tags
    assert t("▲ LONG", "▲ LONG") == ["F▲ LONG", "SEP", "O▲ LONG"]                      # same word: still two tags
    assert t("■ FLAT", "▼ SHORT") == ["F■ FLAT", "SEP", "O▼ SHORT"]
    assert t("▼ SHORT", "— settles today") == ["F▼ SHORT", "SEP", "Osettles today"]
    assert t("— no futures", "…") == ["F— no futures", "SEP", "O…"]
    assert t("??", "??") == ["F—", "SEP", "O—"]
    assert all(x in ip._TAGS for x in t("▲ LONG", "· QUIET"))
    assert ip._TAG_COLOR["■ FLAT"] != ip._TAG_GREY
    assert ip._hp("8 sessions · since 10 Dec", "86% · firm") == "8 sessions · since 10 Dec | 86%"
    assert ip._hp("8 sessions", "— · too few readings") == "8 sessions"
    assert ip._tag_label("SEP") == ip._tag_label("SEPH") == "|" and "SEPH" in ip._TAGS and ip._tag_label("O▼ SHORT") == "▼ SHORT"
    assert ip._hp("1 session · since 21 Dec", "—") == "1 session · since 21 Dec"
    assert ip._hp("—", "—") == "—"


def test_bucket_options_equal_weight_quorum_and_quiet():
    e = date(2026, 12, 29)
    r = lambda f, w="bullish": {"flow5": f, "stance": w}                     # noqa: E731
    mem = ("A", "B", "C", "D", "E")
    # equal weight: mean of shares, not of contracts
    pos = {("A", e): r(0.5), ("B", e): r(0.3), ("C", e): r(-0.2, "bearish"), ("D", e): r(0.1, "balanced")}
    b = xs.bucket_options(pos, mem, e)
    assert b["word"] == "bullish" and b["n_read"] == 4 and abs(b["flow"] - 0.175) < 1e-9
    # a QUIET member does not vote; 2 of 5 reading < 60% -> quiet
    pos = {("A", e): r(-0.5, "bearish"), ("B", e): r(-0.4, "bearish"), ("C", e): r(0.9, "quiet")}
    assert xs.bucket_options(pos, mem, e)["word"] == "quiet"
    assert xs.bucket_options({}, mem, e)["word"] == "no data"
    pos = {(s, e): r(-0.1, "balanced") for s in mem}
    assert xs.bucket_options(pos, mem, e)["word"] == "balanced"
    assert xs.bucket_options(pos, mem, None)["word"] == "no data"


def test_bucket_options_label_settles_and_fails_soft():
    from src.dashboard.views import index_performance as ip
    d, e = date(2026, 12, 21), date(2026, 12, 29)
    pos = {"_day": d, **{(s, e): {"flow5": -0.4, "stance": "bearish"} for s in ("A", "B")}}
    assert ip._bucket_opt_label(pos, ("A", "B"), e) == "▼ SHORT"
    assert ip._bucket_opt_label(pos, ("A", "B"), d) == "— settles today"
    assert ip._bucket_opt_label({"_day": d, "_err": "X"}, ("A", "B"), e) == "—"
    assert ip._bucket_opt_label(pos, ("A", "B"), None) == "—"


def test_basket_opts_reads_renamed_member_under_the_days_name(monkeypatch):
    """On a past date the options files say TATAMOTORS, the panel TMPV: ask under the old name, file under the new."""
    from src.dashboard.views import index_performance as ip
    d, e = date(2025, 6, 2), date(2025, 6, 26)
    monkeypatch.setattr(ip, "cached_index_buckets", lambda *a, **k: pd.DataFrame({"expiry": [pd.Timestamp(e)]}))
    monkeypatch.setattr(ip.xs, "basket", lambda *a, **k: {"buckets": {"Top 10": ["TMPV", "TCS"]}})
    monkeypatch.setattr(ip, "symbol_on", lambda s, day, latest: {"TMPV": "TATAMOTORS"}.get(s, s))
    asked = {}

    def fake_pos(day, want, inst="OPTSTK"):
        asked["want"] = want
        return {(s, x): {"stance": "bullish"} for s, xs_ in want for x in xs_}
    monkeypatch.setattr(ip, "cached_positions", fake_pos)
    out = ip._basket_opts("NIFTY", d, date(2026, 12, 21))
    assert {s for s, _ in asked["want"]} == {"TATAMOTORS", "TCS"}
    assert ("TMPV", e) in out and ("TATAMOTORS", e) not in out and ("TCS", e) in out


def test_members_without_futures_yet_use_their_cash_returns():
    p = _panel(drift={"A": .0}, syms=("A", "B", "C"))
    days = sorted(p["trade_date"].unique())
    late = p[~(p["symbol"].isin(["B", "C"]) & (p["trade_date"] < days[-30]))]        # B, C joined F&O 30 sessions ago
    cash = p[p["slot"] == "near"][["symbol", "trade_date", "ret1"]].rename(columns={"ret1": "r"})
    m = ("A", "B", "C")
    assert xs.bucket_series(late, m, "near")["stance"].iloc[-1] == "no data"
    full, got = xs.bucket_series(p, m, "near"), xs.bucket_series(late, m, "near", cash=cash)
    assert np.allclose(got["z"], full["z"], equal_nan=True) and len(got) == len(full)
    assert (xs.bucket_series(late, m, "near", cash=cash.assign(r=.5))["ret1"].tail(29) ==
            full["ret1"].tail(29)).all()                                             # futures are never replaced
    # the series starts with futures: cash alone makes no rows
    only = xs.bucket_series(late[late["trade_date"] >= days[-30]], m, "near", cash=cash)
    assert len(only) == 30 and only["stance"].iloc[-1] != "no data"


def test_number_columns_are_numbers_and_only_look_like_text(monkeypatch):
    """A click on a title sorts what the table holds: text put 100.0% below 19.2% and Rs 9,000 above Rs 22,497."""
    from src.dashboard.views import index_performance as ip
    r = pd.DataFrame({"Index weight": [19.2, 100.0, np.nan], ip.TV: [22497.4, 9000.0, np.nan], "Weight covered": [67.2, 98.0, 79.96]})
    show = ip._as_shown(r.style, r)._translate(False, False)["body"]
    text = [[c["display_value"] for c in row if c["type"] == "td"] for row in show]
    assert text == [["19.2%", "₹22,497 Cr", "67% ⚠ thin"], ["100.0%", "₹9,000 Cr", "98%"], ["—", "—", "80% ⚠ thin"]]
    assert list(r.sort_values("Index weight")["Index weight"][:2]) == [19.2, 100.0]
    assert ip._NUM_STK["Index weight"](7) == "7.00%" and ip._fit(r, ip.TV) < 200
    one = next(pd.DataFrame([{f"near_{k}": np.nan for k in ("members", "turn_cr", "n_long", "stance", "sessions", "flip", "censored",
                                                               "pressure", "press_word", "since", "worked")} | {"bucket": "Top 10"}]).itertuples())
    assert np.isnan(ip._bucket_cells(one)[ip.TV])
    monkeypatch.setattr(ip, "cached_index_weights", lambda d, s, m: ({"A": 30.0, "B": 20.0}, {}))
    meta = {"buckets": {"Top 2": ("A", "B"), "Rest 2": ("C", "D")}}
    w, note = ip._bucket_weights("X", date(2026, 12, 24), ["Top 2", "Rest 2"], meta)
    assert w[0] == 50.0 and np.isnan(w[1]) and "2 of 4 stocks" in note and "C, D" in note
    monkeypatch.setattr(ip, "cached_index_weights", lambda d, s, m: ({}, {}))
    assert "not known" in ip._bucket_weights("X", date(2026, 12, 24), ["Top 2"], meta)[1]
    monkeypatch.setattr(ip, "cached_index_weights", lambda d, s, m: (dict.fromkeys(m, 25.0), {}))
    assert ip._bucket_weights("X", date(2026, 12, 24), ["Top 2"], meta) == ([50.0], None)


def test_a_price_is_never_cut_and_never_loses_its_first_digit():
    from src.dashboard.views import index_performance as ip
    r = pd.DataFrame({"Stock": ["A", "B"], "Near future": [12345.6, np.nan], ip.TV: [9000.0, 80.0], "Since the flip": ["x" * 40] * 2})
    w = ip._squeeze(r, list(r), 200)                                      # far too little room
    assert w["Near future"] >= 6.8 * len("₹12,345.60") and w["Stock"] == 56
    assert all(ip._num_col(c, None)["alignment"] == "left" for c in ("Near future", "Index weight"))
