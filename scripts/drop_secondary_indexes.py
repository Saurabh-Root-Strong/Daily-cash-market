"""Remove every CREATE INDEX index from the database; tables, rows and primary keys stay.

Why: a damaged DuckDB index hides rows with no error (fno_bhavcopy 1 Dec 2026, fpi_nsdl_flows 23 Dec 2026, cause not
found), and the indexes bring no speed here: DuckDB skips to the right rows by itself. Close the dashboard first.

    venv\\Scripts\\python scripts/drop_secondary_indexes.py [--db path]            list them, change nothing
    venv\\Scripts\\python scripts/drop_secondary_indexes.py --apply [--db path]    write the undo file, then drop

Undo: run the statements in data/index_backups/indexes_<time>.sql.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent


def listing(c) -> list[tuple[str, str, str]]:
    return c.execute("SELECT table_name, index_name, sql FROM duckdb_indexes() WHERE NOT is_unique ORDER BY 1, 2").fetchall()


def contents(c, tables) -> dict:
    """Row count plus a sum of row hashes, which ignores row order."""
    return {t: c.execute(f"SELECT COUNT(*), SUM(HASH(t)::HUGEINT) FROM {t} t").fetchone() for t in tables}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--db", default=str(ROOT / "data" / "market_data.duckdb"))
    ap.add_argument("--undo-dir", default=str(ROOT / "data" / "index_backups"))
    a = ap.parse_args()
    try:
        c = duckdb.connect(a.db, read_only=not a.apply)
    except duckdb.IOException as e:
        print(f"Database is in use: close the dashboard and try again.\n{e}")
        return 2
    with c:
        c.execute("SET memory_limit='2GB'")
        ix = listing(c)
        for t, n, _ in ix:
            print(f"  {t}.{n}")
        print(f"{len(ix)} indexes")
        if not a.apply or not ix:
            return 0
        tables = sorted({t for t, _, _ in ix})
        before = contents(c, tables)
        undo = Path(a.undo_dir) / f"indexes_{datetime.now():%Y%m%d_%H%M%S}.sql"
        undo.parent.mkdir(parents=True, exist_ok=True)
        undo.write_text("".join(s.rstrip().rstrip(";") + ";\n" for _, _, s in ix), encoding="utf-8")
        c.execute("BEGIN")
        try:
            for _, n, _ in ix:
                c.execute(f'DROP INDEX "{n}"')
            if listing(c) or contents(c, tables) != before:
                raise RuntimeError("rows differ or an index is left: nothing changed")
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        c.execute("CHECKPOINT")
        print(f"dropped {len(ix)}; rows and contents of {len(tables)} tables unchanged; undo file {undo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
