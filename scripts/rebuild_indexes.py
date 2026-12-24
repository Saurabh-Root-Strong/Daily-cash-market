"""Check every secondary index of a table against a full read; --apply saves the table, then rebuilds them.

A broken DuckDB index makes `WHERE trade_date = ...` return no rows and no error, so pages silently see less data:
fno_bhavcopy on 1 Dec 2026 (scripts/rebuild_fno_indexes.py), fpi_nsdl_flows on 23 Dec 2026 (all of December).
The cause is not known, so the daily health check now looks for it. Close the dashboard before --apply.

    venv\\Scripts\\python scripts/rebuild_indexes.py                       check all tables but fno_bhavcopy (large)
    venv\\Scripts\\python scripts/rebuild_indexes.py --table fpi_nsdl_flows [--apply] [--db path]
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
MAX_VALUES = 400            # distinct values tested per index: the newest 100 plus an even spread


def indexes(c, table: str) -> dict:
    """{index name: (CREATE statement, first column)}"""
    out = {}
    for name, sql in c.execute("SELECT index_name, sql FROM duckdb_indexes() WHERE table_name = ?", [table]).fetchall():
        out[name] = (sql, re.search(r"\(([^)]*)\)", sql).group(1).split(",")[0].strip().strip('"'))
    return out


def check(c, table: str) -> dict:
    """{index name: rows an equality search on its first column does not return}"""
    out = {}
    for name, (_, col) in indexes(c, table).items():
        want = c.execute(f"SELECT {col}, COUNT(*) FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1").fetchall()
        if len(want) > MAX_VALUES:
            old = want[:-100]
            want = old[::max(1, len(old) // (MAX_VALUES - 100))] + want[-100:]
        lost = sum(n - c.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", [k]).fetchone()[0] for k, n in want)
        print(f"  {table}.{name}: {len(want)} values tested, {lost:,} rows hidden" + ("   <-- BROKEN" if lost else ""))
        out[name] = lost
    return out


def fingerprint(c, table: str) -> tuple:
    return c.execute(f"SELECT COUNT(*), BIT_XOR(HASH(t)), SUM(HASH(t)::HUGEINT) FROM {table} t").fetchone()


def rebuild(c, table: str, backup_dir: Path) -> bool:
    """Save the table, drop and recreate its indexes in one transaction. True when every row is found again."""
    before = fingerprint(c, table)
    backup_dir.mkdir(parents=True, exist_ok=True)
    f = backup_dir / f"{table}_{datetime.now():%Y%m%d_%H%M%S}.parquet"
    c.execute(f"COPY {table} TO '{f.as_posix()}' (FORMAT parquet)")
    saved = c.execute(f"SELECT COUNT(*) FROM read_parquet('{f.as_posix()}')").fetchone()[0]
    if saved != before[0]:
        raise RuntimeError(f"backup holds {saved} of {before[0]} rows: nothing changed")
    print(f"  saved {saved:,} rows to {f}")
    ix = indexes(c, table)
    c.execute("BEGIN")
    try:
        for name in ix:
            c.execute(f'DROP INDEX "{name}"')
        for sql, _ in ix.values():
            c.execute(sql)
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise
    c.execute("CHECKPOINT")
    same = fingerprint(c, table) == before
    left = sum(check(c, table).values())
    print(f"  data unchanged: {same} | rows still hidden: {left}")
    return same and not left and set(indexes(c, table)) == set(ix)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--db", default=str(ROOT / "data" / "market_data.duckdb"))
    ap.add_argument("--backup-dir", default=str(ROOT / "data" / "index_backups"))
    a = ap.parse_args()
    if a.apply and not a.table:
        ap.error("--apply needs --table")
    try:
        c = duckdb.connect(a.db, read_only=not a.apply)
    except duckdb.IOException as e:
        print(f"Database is in use: close the dashboard and try again.\n{e}")
        return 2
    with c:
        have = [r[0] for r in c.execute("SELECT DISTINCT table_name FROM duckdb_indexes() ORDER BY 1").fetchall()]
        if a.table and a.table not in have:
            print(f"{a.table} has no indexes. Tables with indexes: {', '.join(have)}")
            return 2
        bad = {t: b for t in ([a.table] if a.table else [t for t in have if t != "fno_bhavcopy"])
               if (b := sum(check(c, t).values()))}
        if not bad:
            print("All tested values are found.")
            return 0
        if not a.apply:
            print("Broken: " + ", ".join(bad))
            return 1
        return 0 if rebuild(c, a.table, Path(a.backup_dir)) else 1


if __name__ == "__main__":
    sys.exit(main())
