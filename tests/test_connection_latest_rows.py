"""The latest n rows must be the latest n rows, also after rows were re-written (DuckDB 1.5.2, row_group_pruner)."""
from src.data.connection import ConnectionManager


def test_latest_rows_when_most_of_the_newest_block_was_deleted(tmp_path):
    """Without the guard this returned three rows for LIMIT 5: the block's deleted rows were counted as real ones."""
    with ConnectionManager(tmp_path / "x.duckdb").connect() as c:
        c.execute("CREATE TABLE t AS SELECT i::INT AS d, 1.0 AS v FROM range(300000) r(i)")
        c.execute("DELETE FROM t WHERE d BETWEEN 245760 AND 299996")
        got = [r[0] for r in c.execute("SELECT d, v FROM t ORDER BY d DESC LIMIT 5").fetchall()]
    assert got == [299_999, 299_998, 299_997, 245_759, 245_758]


def test_every_connection_carries_the_guard(tmp_path):
    m = ConnectionManager(tmp_path / "y.duckdb")
    for _ in range(2):
        with m.connect() as c:
            assert "row_group_pruner" in c.execute("SELECT current_setting('disabled_optimizers')").fetchone()[0]
