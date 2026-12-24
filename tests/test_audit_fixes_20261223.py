"""Defects found in the 23 Dec 2026 audit of Big Players / FPI flows / the data gap check."""
from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analytics import big_players as bp
from src.analytics import fpi_flows as ff
from src.analytics import signal_backtest as sb
from src.data import health as hl

T = pd.Timestamp


# ── lot sizes ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("end", ["2024-03-28", "2024-12-31", "2025-06-30", "2026-06-30"])
def test_the_last_day_keeps_its_own_count(end):
    s = pd.Series(100.0, index=pd.bdate_range("2024-01-01", end))
    assert bp._lot_adjust(s).iloc[-1] == 100


def test_a_position_nobody_touched_shows_no_change_across_the_2025_lot_change():
    idx = pd.bdate_range("2025-01-02", "2025-02-14")
    size = pd.Series(dict((T(d), v) for d, v in bp._FUT_LOT_PATHS[5])).reindex(idx).ffill().bfill()
    s = 1000 / size                                       # the same exposure in ever bigger lots
    assert bp._lot_adjust(s).diff(21).dropna().abs().max() < .5 and s.diff(21).abs().max() > 20


def test_every_lot_step_on_record():
    total = lambda y, m: np.prod([f for d, f in bp.LOT_STEPS if (d.year, d.month) == (y, m)])
    want = {(2018, 10): 1.12, (2020, 6): .90, (2021, 6): 1.31, (2023, 6): 1.19, (2024, 4): 1.58,
            (2025, 1): .40, (2025, 12): 1.14}
    assert {(d.year, d.month) for d, _ in bp.LOT_STEPS} == set(want)
    for k, v in want.items():
        assert total(*k) == pytest.approx(v, abs=.01), k
    assert [d for d, _ in bp.LOT_STEPS] == sorted((d for d, _ in bp.LOT_STEPS), reverse=True)


def test_lot_change_windows():
    assert bp.lot_change(T("2025-01-15"), T("2025-02-14")) == "approx"
    assert bp.lot_change(T("2025-02-03"), T("2025-03-03")) == ""
    assert bp.lot_change(T("2025-12-30"), T("2026-01-06")) == ""          # starts on the step day itself
    assert bp.lot_change(T("2021-08-02"), T("2021-08-31")) == ""          # rolled in June, not July-October
    assert bp.lot_change(T("2021-06-01"), T("2021-06-30")) == "approx"
    assert bp._lot_adjust(pd.Series(dtype=float)).empty


def test_detail_marks_converted_and_missing_changes():
    from src.dashboard.views.player_stance_table import detail_rows
    sh = {"stance": "up", "sessions": 1, "since": date(2025, 2, 3), "censored": False, "pressure": None}
    book = {**sh, "how": None, "short": sh}
    r = {"fut": book, "opt": book, "net_chg": {5: 10.0, 21: -65262.0}, "net_lot": {5: "", 21: "approx"}}
    a, b = detail_rows(r)
    assert a["Net futures change"] == "+10 contracts" and b["Net futures change"] == "≈ -65,262 contracts"
    r.update(net_chg={5: None, 21: None})
    assert detail_rows(r)[0]["Net futures change"] == "—"


# ── FPI flows ────────────────────────────────────────────────────────────────
def _fpi(n, equity=100.0, debt=0.0, end=date(2026, 12, 22)):
    d = pd.bdate_range(end=end, periods=n)
    eq = np.broadcast_to(np.asarray(equity, float), n)
    return pd.DataFrame([{"trade_date": x, "category": c, "gross_purchase_cr": 1.0, "gross_sales_cr": 1.0,
                          "net_investment_cr": v} for x, e in zip(d, eq) for c, v in (("Equity", e), ("Debt", debt))])


@pytest.fixture
def fpi_db(monkeypatch):
    def load(df):
        def q(sql, params=None):
            c = duckdb.connect()
            c.register("fpi_nsdl_flows", df)
            return c.execute(sql, params or []).df()
        monkeypatch.setattr(ff, "query_dataframe", q)
    return load


@pytest.mark.parametrize("days", [15, 30, 60, 90])
def test_allocation_window_is_the_window_it_names(fpi_db, days):
    df = _fpi(150)
    fpi_db(df)
    end = date(2026, 12, 22)
    want = df[(df.category == "Equity") & (df.trade_date >= T(end - timedelta(days=days)))].net_investment_cr.sum()
    got = ff.get_fpi_category_breakdown(end, days).set_index("category").net_investment_cr["Equity"]
    trend = ff.get_fpi_summary(end, days)
    assert got == want == trend[trend.category == "Equity"].net_investment_cr.sum()


def test_fpi_summary_describes_and_does_not_forecast(fpi_db):
    fpi_db(_fpi(120, equity=np.arange(120)))
    o = ff.get_fpi_15d_outlook(date(2026, 12, 22))
    assert "signal" not in o and "score" not in o
    assert o["rank_pct"] == 100 and o["equity_15d"] == sum(range(105, 120)) and o["last"] == date(2026, 12, 22)
    assert not any(w in o["rationale"].upper() for w in ("BULLISH", "BEARISH", "OUTLOOK"))


def test_fpi_summary_short_empty_and_two_sided_selling(fpi_db):
    fpi_db(_fpi(6, equity=-1000, debt=-500))
    o = ff.get_fpi_15d_outlook(date(2026, 12, 22))
    assert o["days_of_data"] == 6 and o["rank_pct"] is None and o["capital_flight"]
    fpi_db(_fpi(6).iloc[:0])
    o = ff.get_fpi_15d_outlook(date(2026, 12, 22))
    assert o["days_of_data"] == 0 and "No FPI data" in o["rationale"]


# ── gap check ────────────────────────────────────────────────────────────────
DAYS = [d.date() for d in pd.bdate_range(end=date.today() - timedelta(days=4), periods=10)]


def _health(monkeypatch, hide=(), drop=(), fail=None, gone=None):
    """Every table holds 2 rows a day; `hide` = dates only an index search loses, `drop` = dates truly absent."""
    def q(sql, params=None):
        t = next((x for x in hl._SOURCES if f"FROM {x} " in sql + " "), None)
        if "UNION SELECT" in sql:
            return pd.DataFrame({"trade_date": [T(d) for d in DAYS[::-1]]})
        fpi = t == "fpi_nsdl_flows"
        if fpi and fail:
            raise RuntimeError(fail)
        if fpi and gone:
            raise RuntimeError("Catalog Error: Table with name fpi_nsdl_flows does not exist!")
        have = [d for d in DAYS if not (fpi and d in drop)]
        if "UNION ALL" in sql or "AS i" in sql:
            return pd.DataFrame({"i": range(len(have)), "n": [0 if fpi and d in hide else 2 for d in have]})
        return pd.DataFrame({"trade_date": [T(d) for d in have], "n": 2})
    monkeypatch.setattr(hl, "query_dataframe", q)
    h = hl.run_health_check(10)
    assert all(s.level == "ok" for k, s in h.sources.items() if k != "fpi_nsdl_flows")
    return h.sources["fpi_nsdl_flows"]


def test_hidden_rows_are_not_called_missing(monkeypatch):
    s = _health(monkeypatch, hide=DAYS[-3:])
    assert s.level == "error" and s.hidden_dates == DAYS[-3:] and not s.missing_dates
    assert "stored" in s.problem and "rebuild_indexes.py --table fpi_nsdl_flows" in s.fix


def test_truly_missing_fpi_names_a_command_that_fetches_fpi(monkeypatch):
    s = _health(monkeypatch, drop=DAYS[:2])
    assert s.level == "error" and s.missing_dates == DAYS[:2] and "fill-gaps" not in s.fix and "fpi" in s.fix


def test_a_failed_check_is_not_ten_missing_sessions(monkeypatch):
    s = _health(monkeypatch, fail="IO Error: file is being used by another process")
    assert s.level == "warn" and not s.missing_dates and "could not be checked" in s.problem and s.fix == ""
    s = _health(monkeypatch, gone=True)
    assert s.level == "error" and len(s.missing_dates) == 10


def test_hidden_finds_rows_a_real_search_loses(monkeypatch):
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT DATE '2026-12-01' + i::INT AS trade_date FROM range(3) r(i)")
    monkeypatch.setattr(hl, "query_dataframe", lambda sql, params=None: con.execute(sql).df())
    d = [date(2026, 12, 1) + timedelta(days=i) for i in range(3)]
    assert hl._hidden("t", dict.fromkeys(d, 1)) == [] and hl._hidden("t", {d[0]: 1, d[1]: 2}) == [d[1]]
    assert hl._hidden("t", {}) == []


# ── index rebuild tool ───────────────────────────────────────────────────────
def test_rebuild_keeps_every_row_and_index(tmp_path):
    f = Path(__file__).resolve().parent.parent / "scripts" / "rebuild_indexes.py"
    spec = importlib.util.spec_from_file_location("rebuild_indexes", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    c = duckdb.connect(str(tmp_path / "x.duckdb"))
    c.execute("CREATE TABLE t(d DATE, k VARCHAR, v DOUBLE, PRIMARY KEY(d, k))")
    c.execute("INSERT INTO t SELECT DATE '2024-01-01' + (i // 2)::INT, (i % 2)::VARCHAR, i FROM range(1500) r(i)")
    c.execute("CREATE INDEX i_d ON t(d)")
    c.execute("CREATE INDEX i_kv ON t(k, v)")
    before = m.fingerprint(c, "t")
    assert set(m.indexes(c, "t")) == {"i_d", "i_kv"} and m.check(c, "t") == {"i_d": 0, "i_kv": 0}
    assert m.rebuild(c, "t", tmp_path / "bak")
    assert m.fingerprint(c, "t") == before and len(list((tmp_path / "bak").glob("t_*.parquet"))) == 1
    with pytest.raises(duckdb.ConstraintException):                 # the primary key still guards the table
        c.execute("INSERT INTO t VALUES (DATE '2024-01-01', '0', 1)")


# ── signal backtest ──────────────────────────────────────────────────────────
def _bt(monkeypatch, verdict, opens, closes):
    import src.analytics.market_intelligence as mi
    days = [d.date() for d in pd.bdate_range("2026-01-01", periods=len(closes))]
    cl = pd.Series(closes, dtype=float)
    px = pd.DataFrame({"trade_date": days, "open_val": opens, "close_val": closes, "pct_chg": 100 * cl.pct_change()})
    monkeypatch.setattr(sb, "query_dataframe", lambda sql, p=None: px if "index_data" in sql else px[["trade_date"]])
    v = SimpleNamespace(direction=verdict, confidence="LOW", squeeze_risk=False, short_covering_active=False,
                        key_driver="", key_risk="")
    monkeypatch.setattr(mi, "get_market_intelligence",
                        lambda d, lookback_days=45: SimpleNamespace(market_view="x", tomorrow_verdict=v, composite_score=0))
    return sb.run_signal_backtest(days[-1], backtest_days=10)


def test_an_overnight_gap_earns_nothing(monkeypatch):
    c = 100 * 1.01 ** np.arange(40)                                 # +1% a day, all of it before the open
    b = _bt(monkeypatch, "UP", c, c)
    assert b.total_signals and b.cumulative_pnl == pytest.approx(0) and b.hit_rate_directional == 0
    assert b.records[0].next_day_pct == pytest.approx(1) and b.records[0].actual_direction == "SIDEWAYS"


def test_a_short_earns_the_fall_after_the_open(monkeypatch):
    c = np.full(40, 100.0)
    b = _bt(monkeypatch, "DOWN", c / 0.99, c)
    assert b.hit_rate_directional == 1 and b.avg_pnl_per_signal == pytest.approx(1) and b.base_rate == 1


def test_losing_from_the_start_is_a_drawdown(monkeypatch):
    c = np.full(40, 100.0)
    b = _bt(monkeypatch, "UP", c / 0.99, c)
    assert b.max_drawdown == pytest.approx(b.cumulative_pnl) and b.max_drawdown < 0


def test_a_day_without_an_open_is_skipped_not_scored_zero(monkeypatch):
    c = np.full(40, 100.0)
    o = c.copy()
    o[-1], o[-2] = 0, np.nan
    assert _bt(monkeypatch, "UP", c, c).total_signals - _bt(monkeypatch, "UP", o, c).total_signals == 2


# ── FPI page follows the chosen date ─────────────────────────────────────────

def test_fpi_dates_are_plain_dates(monkeypatch):
    import datetime as dt
    import pandas as pd
    from src.analytics import fpi_flows as f
    monkeypatch.setattr(f, "query_dataframe", lambda *a, **k: pd.DataFrame(
        {"trade_date": pd.to_datetime(["2026-12-22", "2026-12-21"]),
         "min_d": pd.to_datetime(["2026-05-04"] * 2),
         "max_d": pd.to_datetime(["2026-12-22"] * 2)}))
    assert dt.date(2026, 12, 21) in f.get_fpi_available_dates()
    assert f.get_fpi_date_range() == (dt.date(2026, 5, 4), dt.date(2026, 12, 22))


def test_fpi_date_range_empty_table(monkeypatch):
    import pandas as pd
    from src.analytics import fpi_flows as f
    monkeypatch.setattr(f, "query_dataframe", lambda *a, **k: pd.DataFrame(
        {"min_d": [pd.NaT], "max_d": [pd.NaT]}))
    assert f.get_fpi_date_range() == (None, None)


def test_pick_fpi_date_never_jumps_forward():
    import datetime as dt
    from src.analytics.fpi_flows import pick_fpi_date
    have = [dt.date(2026, 12, 22), dt.date(2026, 12, 18), dt.date(2026, 5, 4)]
    assert pick_fpi_date(dt.date(2026, 12, 18), have) == (dt.date(2026, 12, 18), "")
    day, note = pick_fpi_date(dt.date(2026, 12, 21), have)
    assert day == dt.date(2026, 12, 18) and "last day before" in note
    day, note = pick_fpi_date(dt.date(2025, 1, 1), have)
    assert day == dt.date(2026, 12, 22) and "starts on 04 May 2026" in note
    assert pick_fpi_date(dt.date(2026, 1, 1), []) == (dt.date(2026, 1, 1), "")


# ── NSDL archive pages ───────────────────────────────────────────────────────
def _page(*rows):
    cell = lambda r: "".join(f"<td>{x}</td>" for x in r)
    head = "<tr><td>Reporting Date</td><td>Gross Purchases</td></tr>"
    return "<table>" + head + "".join(f"<tr>{cell(r)}</tr>" for r in rows) + "</table>"


def _block(name, buy, sell, first=()):
    net = buy - sell
    n = f"({-net:.2f})" if net < 0 else f"{net:.2f}"
    return [(*first, name, "Stock Exchange", buy, sell, n, 0), ("Sub-total", buy, sell, n, 0)]


def test_old_debt_rows_are_debt_and_month_totals_are_not_the_last_day():
    from src.ingestion.fpi_nsdl_fetcher import _parse_nsdl_html
    df = _parse_nsdl_html(_page(
        *_block("Equity", 100.0, 40.0, ("31-Jan-2018",)), *_block("Debt", 10.0, 30.0), ("Total", 110.0, 70.0, "40.00", 0),
        *_block("Equity", 900.0, 100.0, ("Total for January",)), *_block("Debt", 500.0, 100.0),
        ("Total", 1400.0, 200.0, "1200.00", 0)))
    assert dict(zip(df.category, df.net_investment_cr)) == {"Equity": 60.0, "Debt": -20.0}
    assert df.attrs["bad_days"] == {}


def test_an_unknown_category_is_reported_not_added_to_its_neighbour():
    from src.ingestion.fpi_nsdl_fetcher import _parse_nsdl_html
    df = _parse_nsdl_html(_page(
        *_block("Equity", 100.0, 40.0, ("02-Jan-2018",)), *_block("Something New", 25.0, 0.0),
        ("Total", 125.0, 40.0, "85.00", 0)))
    assert df.net_investment_cr.tolist() == [60.0]
    assert df.attrs["bad_days"] == {date(2018, 1, 2): 25.0}


# ── indexes ──────────────────────────────────────────────────────────────────
def test_the_schema_creates_no_secondary_index(temp_db):
    from src.data.repository import query_dataframe
    assert query_dataframe("SELECT COUNT(*) n FROM duckdb_indexes() WHERE NOT is_unique").n[0] == 0


def test_dropping_indexes_keeps_rows_and_primary_key(tmp_path, monkeypatch):
    import sys, duckdb
    sys.path.insert(0, "scripts")
    import drop_secondary_indexes as d
    db = str(tmp_path / "a.duckdb")
    with duckdb.connect(db) as c:
        c.execute("CREATE TABLE t(k DATE, v INT, PRIMARY KEY(k, v)); CREATE INDEX i ON t(k)")
        c.execute("INSERT INTO t SELECT DATE '2026-01-01' + (r % 50)::INT, r FROM range(5000) x(r)")
    monkeypatch.setattr(sys, "argv", ["x", "--db", db, "--undo-dir", str(tmp_path), "--apply"])
    assert d.main() == 0
    with duckdb.connect(db) as c:
        assert d.listing(c) == [] and c.execute("SELECT COUNT(*) FROM t WHERE k = DATE '2026-01-05'").fetchone()[0] == 100
        with pytest.raises(duckdb.ConstraintException):
            c.execute("INSERT INTO t VALUES (DATE '2026-01-01', 0)")
        c.execute(next(tmp_path.glob("indexes_*.sql")).read_text())          # the undo file works
        assert len(d.listing(c)) == 1
