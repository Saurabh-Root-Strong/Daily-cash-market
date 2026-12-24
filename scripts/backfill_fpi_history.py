"""FPI (foreign portfolio investor) daily flows for past months, from NSDL's public archive page.

fpi_nsdl_flows started on 4 May 2026 because the daily job only reads the current month.

    venv\\Scripts\\python scripts/backfill_fpi_history.py --from 2013-01           download and check, database untouched
    venv\\Scripts\\python scripts/backfill_fpi_history.py --from 2013-01 --apply   also store the days the table lacks

Pages are kept in data/fpi_archive, so a rerun continues where it stopped. A day is stored only when its categories
add up to NSDL's own total for that day. Days already in the table are never touched. Close the dashboard for --apply.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.ingestion.fpi_nsdl_fetcher import FPINSDLFetcher, _parse_nsdl_html  # noqa: E402

CACHE = ROOT / "data" / "fpi_archive"


def month_frame(f: FPINSDLFetcher, y: int, m: int) -> pd.DataFrame:
    p = CACHE / f"{y}-{m:02d}.html.gz"
    if p.exists():
        html = gzip.decompress(p.read_bytes()).decode("utf-8")
        df = _parse_nsdl_html(html)
    else:
        for wait in (3, 10, 30):
            try:
                html = f.fetch_archive(y, m)
                break
            except Exception as e:                      # noqa: BLE001 - network: wait and try again
                print(f"  {y}-{m:02d}: {e}; waiting {wait}s", flush=True)
                time.sleep(wait)
        else:
            return pd.DataFrame()
        df = _parse_nsdl_html(html)
        time.sleep(1.0)
    if df.empty:
        return df
    bad = set(df.attrs.get("bad_days", {}))
    inside = df.trade_date.map(lambda d: (d.year, d.month) == (y, m))
    if not inside.all():
        print(f"  {y}-{m:02d}: page holds another month, not used")
        return pd.DataFrame()
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(html.encode("utf-8")))
    if bad:
        print(f"  {y}-{m:02d}: left out, do not add up: {sorted(map(str, bad))}")
    return df[~df.trade_date.isin(bad)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2013-01")
    ap.add_argument("--to", dest="end", default=f"{date.today():%Y-%m}")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    f, frames, empty = FPINSDLFetcher(), [], []
    for p in pd.period_range(a.start, a.end, freq="M"):
        df = month_frame(f, p.year, p.month)
        (frames if len(df) else empty).append(df if len(df) else str(p))
    if empty:
        print("No usable page:", ", ".join(empty))
    if not frames:
        return 1
    new = pd.concat(frames, ignore_index=True)
    new.to_parquet(CACHE / "parsed.parquet")
    print(f"{new.trade_date.nunique():,} days, {new.trade_date.min()} to {new.trade_date.max()}, {len(new):,} rows")
    if not a.apply:
        return 0
    from src.data.repository import upsert_fpi_flows
    from src.analytics.fpi_flows import get_fpi_available_dates
    have = set(get_fpi_available_dates())
    add = new[~new.trade_date.isin(have)]
    if add.empty:
        print("Nothing to add.")
        return 0
    print(f"stored {upsert_fpi_flows(add):,} rows for {add.trade_date.nunique():,} new days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
