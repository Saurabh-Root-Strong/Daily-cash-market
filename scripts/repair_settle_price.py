"""Rewrite fno_bhavcopy.settle_price as the previous session's close on sessions that hold the
same-day settlement instead (the DAT fallback file). Dry run unless --apply.

    venv\\Scripts\\python scripts/repair_settle_price.py                 # 2025-10-01, 2026-11-23
    venv\\Scripts\\python scripts/repair_settle_price.py --apply
    venv\\Scripts\\python scripts/repair_settle_price.py --legacy        # also Jan 2022 - Jul 2024

The old values go to data/repair_backup/settle_price_<stamp>.parquet before anything is written,
and only settle_price is touched. A contract with no row in the previous session keeps its value
in the dry-run count as 'no previous row' and is set to NULL when applied.
Stop the dashboard (:8501) first: DuckDB allows one writing process.
"""
import argparse
import datetime as dt
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import duckdb

BAD = ["2025-10-01", "2026-11-23"]
ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--legacy", action="store_true")
a = ap.parse_args()

c = duckdb.connect(os.path.join(ROOT, "data", "market_data.duckdb"), read_only=not a.apply)
days = [str(x[0])[:10] for x in c.execute("SELECT DISTINCT trade_date FROM fno_bhavcopy ORDER BY 1").fetchall()]
prev = dict(zip(days[1:], days[:-1]))
todo = [d for d in days if d in BAD or (a.legacy and d < "2024-07-24")]
todo = [d for d in todo if d in prev]
JOIN = """n.instrument = p.instrument AND n.symbol = p.symbol AND n.expiry_date = p.expiry_date
          AND n.strike_price = p.strike_price AND n.option_type = p.option_type"""
skip = []
for d in todo:
    n, same, hit, miss = c.execute(f"""
        SELECT COUNT(*), AVG(CASE WHEN n.contracts > 0 AND n.instrument LIKE 'FUT%' THEN (ABS(n.settle_price - n.close_price) < 0.005)::INT END),
               SUM((p.symbol IS NOT NULL)::INT), SUM((p.symbol IS NULL)::INT)
        FROM fno_bhavcopy n LEFT JOIN fno_bhavcopy p ON p.trade_date = ? AND {JOIN}
        WHERE n.trade_date = ?""", [prev[d], d]).fetchone()
    # judged on futures: options settle theoretically, so even a same-day file differs from its close
    if d in BAD and (same or 0) < 0.80:
        skip.append(d)
    if d in BAD or not a.legacy:
        print(f"{d}: {n:,} rows, settle = own close on {same or 0:.0%} of traded futures; previous session {prev[d]}: "
              f"{hit:,} matched, {miss:,} no previous row" + ("  -> already correct, skipped" if d in skip else ""))
todo = [d for d in todo if d not in skip]
print(f"{len(todo)} session(s) to rewrite")
if not a.apply or not todo:
    print("dry run: nothing written" if not a.apply else "nothing to do")
    raise SystemExit

out = os.path.join(ROOT, "data", "repair_backup")
os.makedirs(out, exist_ok=True)
f = os.path.join(out, f"settle_price_{dt.datetime.now():%Y%m%d_%H%M%S}.parquet").replace("\\", "/")
marks = ", ".join(f"DATE '{d}'" for d in todo)
c.execute(f"""COPY (SELECT trade_date, instrument, symbol, expiry_date, strike_price, option_type, settle_price
                    FROM fno_bhavcopy WHERE trade_date IN ({marks})) TO '{f}' (FORMAT PARQUET)""")
print("backup:", f)
c.execute("BEGIN")
for d in todo:
    c.execute("CREATE OR REPLACE TEMP TABLE pc AS SELECT instrument, symbol, expiry_date, strike_price, option_type, "
              "close_price FROM fno_bhavcopy WHERE trade_date = ?", [prev[d]])
    c.execute("UPDATE fno_bhavcopy SET settle_price = NULL WHERE trade_date = ?", [d])
    c.execute("""UPDATE fno_bhavcopy AS n SET settle_price = p.close_price FROM pc p
                 WHERE n.trade_date = ? AND """ + JOIN, [d])
c.execute("COMMIT")
print("done")
