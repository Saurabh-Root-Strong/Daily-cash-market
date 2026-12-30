"""connection._open: DuckDB's in-process attach race is retried, real errors are not."""
from types import SimpleNamespace

import duckdb
import pytest

from src.data import connection as c


def test_attach_race_is_retried(monkeypatch):
    calls = {"n": 0}
    conn = SimpleNamespace(execute=lambda sql: None)

    def fake(path, read_only=False):
        calls["n"] += 1
        if calls["n"] < 3:
            raise duckdb.BinderException('Binder Error: Unique file handle conflict: Cannot attach "market_data" - '
                                         'the database file "x.duckdb" is already attached by database "market_data"')
        return conn

    monkeypatch.setattr(c.duckdb, "connect", fake)
    assert c._open("x.duckdb", False) is conn and calls["n"] == 3
    # an in-process race is not the nightly job's lock: pages must not say 'update running'
    assert not c.is_lock_error(duckdb.BinderException("Unique file handle conflict: Cannot attach"))


def test_real_binder_error_is_raised(monkeypatch):
    def fake(path, read_only=False):
        raise duckdb.BinderException("Binder Error: Referenced column \"nope\" not found")

    monkeypatch.setattr(c.duckdb, "connect", fake)
    with pytest.raises(duckdb.BinderException):
        c._open("x.duckdb", False)


def test_threads_reading_together_do_not_fail():
    """The real file, 8 threads opening and closing at once (failed before the retry)."""
    from concurrent.futures import ThreadPoolExecutor
    from src.data.repository import query_dataframe
    try:
        query_dataframe("SELECT 1", [])
    except Exception:                                                  # noqa: BLE001
        pytest.skip("database not available")
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda i: len(query_dataframe("SELECT ? AS x", [i])), range(400)))
    assert out == [1] * 400
