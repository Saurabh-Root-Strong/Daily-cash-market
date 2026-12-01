"""Check the indexes of fno_bhavcopy against a full scan; --apply drops and recreates them.

On 1 Dec 2026 all four were corrupt: `WHERE trade_date = '2025-10-01'` (and 2026-08-31) returned
no rows at all and 63 symbols lost some, while a full scan showed every row present. DuckDB
trusts the index, so every page silently saw less data. Stop the dashboard first.

    venv\\Scripts\\python scripts/rebuild_fno_indexes.py [--apply] [--db path]
"""
import argparse
import os

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = {"trade_date": "idx_fnob_date", "symbol": "idx_fnob_symbol", "expiry_date": "idx_fnob_expiry",
        "instrument": "idx_fnob_instrument"}
ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--db", default=os.path.join(ROOT, "data", "market_data.duckdb"))
a = ap.parse_args()


def check(c) -> int:
    bad = 0
    for col in COLS:
        want = c.execute(f"SELECT {col}, COUNT(*) FROM fno_bhavcopy GROUP BY 1").fetchall()
        wrong = [(k, n, g) for k, n in want
                 if (g := c.execute(f"SELECT COUNT(*) FROM fno_bhavcopy WHERE {col} = ?", [k]).fetchone()[0]) != n]
        bad += len(wrong)
        print(f"  {col}: {len(wrong)} of {len(want)} values wrong, {sum(n - g for _, n, g in wrong):,} rows hidden")
    return bad


c = duckdb.connect(a.db, read_only=not a.apply)
print("before:")
bad = check(c)
if a.apply and bad:
    n0 = c.execute("SELECT COUNT(*) FROM fno_bhavcopy").fetchone()[0]
    for name in COLS.values():
        c.execute(f"DROP INDEX IF EXISTS {name}")
    c.execute("CHECKPOINT")
    for col, name in COLS.items():
        c.execute(f"CREATE INDEX {name} ON fno_bhavcopy({col})")
    c.execute("CHECKPOINT")
    print("after:")
    left = check(c)
    assert c.execute("SELECT COUNT(*) FROM fno_bhavcopy").fetchone()[0] == n0
    print("rows unchanged:", f"{n0:,}", "| still wrong:", left)
c.close()
