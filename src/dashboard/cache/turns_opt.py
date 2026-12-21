"""
Options read for the F&O Trades lists, built in the background.

One stock's options read is the Options Analysis "Expiry by expiry" table (options_stance.contract_table)
plus its whole-book 5-session word (options_stance.book_read): ~6 s a stock, too slow to draw a list
with. So the listed stocks are read on daemon threads, each result written to
data/options_stance/turns_opt_<YYYYMMDD>.parquet as it lands, and the list shows "⏳" until then.

Per stock: lean (book word), near / next (Positions say), near_flow / next_flow (Helping − pushing,
5 sessions), err (exception name when every try failed: usually the nightly job holding the database).
"""
from __future__ import annotations

import os
import queue
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

AUTO_BUILD = True            # tests switch it off: no threads behind a headless render
_WORKERS = 3
_TRIES = 3
_LOCK = threading.Lock()
_COLS = ["symbol", "lean", "near", "next", "near_flow", "next_flow", "err", "stamp"]
_STAMPS: dict = {}


def _file(day: date) -> Path:
    d = Path(__file__).resolve().parents[3] / "data" / "options_stance"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"turns_opt_{pd.Timestamp(day):%Y%m%d}.parquet"


def _load(day: date) -> pd.DataFrame:
    f = _file(day)
    if not f.exists():
        return pd.DataFrame(columns=_COLS)
    try:
        return pd.read_parquet(f)
    except Exception:                                                  # noqa: BLE001 - half-written: rebuild
        return pd.DataFrame(columns=_COLS)


def stamp(day: date) -> str:
    """The day's stock-options file identity (rows, open interest): a re-loaded or repaired bhavcopy for
    the same date changes it, and reads taken from the old file are read again. Kept 5 minutes."""
    hit = _STAMPS.get(day)
    if hit and time.time() - hit[1] < 300:
        return hit[0]
    from src.data.repository import query_dataframe
    try:
        d = query_dataframe("""SELECT COUNT(*) n, SUM(open_interest) o FROM fno_bhavcopy
                               WHERE trade_date = ? AND instrument = 'OPTSTK'""", [day])
        v = f"{int(d['n'].iloc[0])}_{int(d['o'].iloc[0] or 0) % 1_000_000_007}"
    except Exception:                                                  # noqa: BLE001 - lock: keep what we have
        return hit[0] if hit else ""
    _STAMPS[day] = (v, time.time())
    return v


def read_one(day: date, sym: str) -> dict:
    """One stock's row. Never raises."""
    from src.analytics import options_stance as osn
    last = ""
    for k in range(_TRIES):
        try:
            tb = osn.contract_table(day, sym, "OPTSTK")
            break
        except Exception as exc:                                       # noqa: BLE001 - lock / transient
            last = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"     # the message, not just the kind
            time.sleep(1.5 * (k + 1))
    else:
        return {"symbol": sym, "err": last or "error", "stamp": stamp(day)}
    out = {"symbol": sym, "err": "", "lean": "no data", "near": "no data", "next": "no data",
           "near_flow": np.nan, "next_flow": np.nan, "stamp": stamp(day)}
    if tb is None or tb.empty:
        return out
    out["lean"] = osn.book_read(tb)["word"]
    for r in tb.itertuples():
        if r.slot in ("near", "next"):
            out[r.slot] = getattr(r, "stance", "no data") or "no data"
            fl = getattr(r, "flow5", np.nan)
            out[f"{r.slot}_flow"] = float(fl) if fl is not None and np.isfinite(fl) else np.nan
    return out


def _save(day: date, rows: list) -> None:
    with _LOCK:
        old = _load(day)
        new = pd.DataFrame(rows).reindex(columns=_COLS)
        df = pd.concat([old[~old["symbol"].isin(new["symbol"])], new], ignore_index=True)
        f = _file(day)
        # per process and thread: two dashboards on :8501 (it happens) must not share one temp file
        tmp = f.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(f)


def _name(day: date) -> str:
    return f"ft-opt-{pd.Timestamp(day):%Y%m%d}"


def _running(day: date) -> bool:
    # by thread NAME, not module state: a Streamlit re-import resets module globals while the old
    # threads still run, and a second build would read every stock twice
    return any(t.name.startswith(_name(day)) and t.is_alive() for t in threading.enumerate())


def _start(day: date, symbols: list) -> None:
    q: queue.Queue = queue.Queue()
    for s in symbols:
        q.put(s)

    def work():
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                return
            _save(day, [read_one(day, s)])

    for i in range(min(_WORKERS, len(symbols))):
        threading.Thread(target=work, name=f"{_name(day)}-{i}", daemon=True).start()


def get(day: date, symbols: list, retry_failed: bool = False) -> tuple[pd.DataFrame, int]:
    """(rows read so far for `symbols`, failed ones included with `err` set; how many are not read yet).
    Starts a build for the missing (in `symbols` order). A failed read (lock, error) is retried only
    when `retry_failed` (a full page load), never on the list's timer: a stock that always fails
    would otherwise restart the build every few seconds."""
    have = _load(day)
    have = have[have["symbol"].isin(symbols)]
    cur = stamp(day)
    if cur and "stamp" in have:                      # reads from an older copy of the day's file: read again
        have = have[have["stamp"].fillna("") == cur]
    seen = set(have["symbol"])
    missing = [s for s in dict.fromkeys(symbols) if s not in seen]
    failed = list(have.loc[have["err"].fillna("") != "", "symbol"]) if retry_failed else []
    todo = missing + failed
    if todo and AUTO_BUILD and not _running(day):
        _start(day, todo)
    return have.set_index("symbol"), len(missing) + len(failed)
