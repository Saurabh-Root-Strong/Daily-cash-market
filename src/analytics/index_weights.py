"""
Index weights for any session, from NSE's own published weights.

SOURCE: NSE's live constituents feed (indexTrackerApi getConstituents, `weightage`, sums to 100). The
eqbtst app saves one file a day (Equity_Intra_BTST/data/index_mgmt/weights_<CODE>_<YYYYMMDD>.json);
this module keeps its own copy in data/index_weights/ (sync_from_eqbtst) so DCM does not depend on
that app staying up, and can fetch the feed itself (fetch_live).

TIMING: a file dated D holds the weights at the CLOSE OF THE SESSION BEFORE D (the feed weights by the
previous close). Measured 17 Dec 2026: drifting the 15 Oct file forward on that assumption matched
every later file to 0.007pp mean, 0.30pp worst (Nifty; Bank 0.008, Midcap 0.014); assuming the same
session was 5-20x worse.

ANY OTHER SESSION: an index weight is (free-float cap) / (sum), so between NSE's quarterly free-float
updates it moves only with price: w_i(d) = w_i(s) x G_i(s->d) / sum_j w_j(s) x G_j(s->d), G = the
split/bonus-adjusted price growth (adjusted_returns.ret_sql). The nearest file is drifted. Before the
first file (15 Oct 2026) this drifts BACKWARDS and ignores any free-float update in between: an
estimate, labelled as such. A member missing from the file (a basket change since) has no weight.
"""
from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
SNAP_DIR = _ROOT / "data" / "index_weights"
EQBTST_DIR = _ROOT.parent / "Equity_Intra_BTST" / "data" / "index_mgmt"
NSE_NAME = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK", "FINNIFTY": "NIFTY FIN SERVICE",
            "MIDCPNIFTY": "NIFTY MID SELECT"}
# the sector indices (Index Performance -> F&O sectors): nobody else saves these, DCM fetches them nightly
from src.analytics.sector_index import SECTORS as _SECTORS  # noqa: E402
NSE_NAME.update({k: v[0] for k, v in _SECTORS.items()})
NSE_NAME["N500"] = "NIFTY 500"        # members only: the stock list filter on Sector Performance (stock_lists)
EXACT_DAYS = 7          # sessions of drift still called "NSE weight"; beyond, "≈ drifted"


def sync_from_eqbtst() -> int:
    """Copy daily weight files from eqbtst that DCM does not have yet. Returns files copied."""
    if not EQBTST_DIR.exists():
        return 0
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in EQBTST_DIR.glob("weights_*_2*.json"):
        dst = SNAP_DIR / f.name
        if not dst.exists():
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
                if j.get("w") and abs(sum(j["w"].values()) - 100) < 2:
                    shutil.copy2(f, dst)
                    n += 1
            except Exception:                                          # noqa: BLE001 - skip a bad file
                continue
    return n


def fetch_live(code: str, timeout: float = 10.0) -> Optional[Path]:
    """NSE's constituents feed -> data/index_weights/weights_<CODE>_<today>.json. None on any failure."""
    import requests
    from urllib.parse import quote
    name = NSE_NAME.get(code)
    if not name:
        return None
    try:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                          "Accept": "application/json,text/plain,*/*", "Referer": "https://www.nseindia.com/"})
        s.get("https://www.nseindia.com/market-data/live-equity-market", timeout=timeout)
        u = ("https://www.nseindia.com/api/NextApi/apiClient/indexTrackerApi?functionName=getConstituents"
             f"&&index={quote(name, safe='')}&&noofrecords=0")
        rows = s.get(u, timeout=timeout).json().get("data") or []
        # the feed names the stock `cmSymbol` (22 Dec 2026); older shapes used symbol / Symbol
        w = {}
        for r in rows:
            s, v = r.get("cmSymbol") or r.get("symbol") or r.get("Symbol"), r.get("weightage", r.get("Weightage"))
            if s and v is not None:
                w[str(s)] = float(v)
    except Exception:                                                  # noqa: BLE001
        return None
    if not w or abs(sum(w.values()) - 100) > 2:
        return None
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    f = SNAP_DIR / f"weights_{code}_{today:%Y%m%d}.json"
    f.write_text(json.dumps({"day": today.isoformat(), "w": w}), encoding="utf-8")
    return f


def refresh(codes=tuple(NSE_NAME)) -> dict:
    """Nightly: copy eqbtst's files; fetch from NSE only for an index with no file today."""
    out = {"copied": sync_from_eqbtst(), "fetched": []}
    for c in codes:
        if not (SNAP_DIR / f"weights_{c}_{date.today():%Y%m%d}.json").exists() and fetch_live(c):
            out["fetched"].append(c)
    return out


def snapshots(code: str) -> list:
    """[(file date, {symbol: weight})] oldest first, from DCM's copy (synced from eqbtst first)."""
    sync_from_eqbtst()
    out = []
    for f in sorted(SNAP_DIR.glob(f"weights_{code}_2*.json")):
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            out.append((pd.Timestamp(j["day"]), {str(k): float(v) for k, v in j["w"].items()}))
        except Exception:                                              # noqa: BLE001
            continue
    return out


def _growth(syms: list, d0: pd.Timestamp, d1: pd.Timestamp) -> tuple:
    """(adjusted price growth close(d0) -> close(d1) per symbol, sessions between). d1 may precede d0."""
    from src.analytics.adjusted_returns import ret_sql, symbol_sql
    from src.data.repository import query_dataframe
    lo, hi = min(d0, d1), max(d0, d1)
    if lo == hi:
        return pd.Series(1.0, index=syms), 0
    names = ",".join("'" + s.replace("'", "") + "'" for s in syms)
    q = query_dataframe(f"""SELECT {symbol_sql()} AS sym, trade_date, {ret_sql()} AS r FROM daily_data
                            WHERE series = 'EQ' AND trade_date > ? AND trade_date <= ?
                              AND {symbol_sql()} IN ({names})""", [lo.date(), hi.date()])
    if q.empty:
        return pd.Series(1.0, index=syms), 0
    r = q.pivot_table(index="trade_date", columns="sym", values="r").reindex(columns=syms)
    g = (1.0 + r.fillna(0.0) / 100.0).prod()
    return (g if d1 >= d0 else 1.0 / g), int(len(r))


def _sessions_before(days: list) -> list:
    """For each file date, the last session strictly before it (one query)."""
    from src.data.repository import query_dataframe
    lo = min(days) - pd.Timedelta(days=15)
    q = query_dataframe("SELECT DISTINCT trade_date d FROM daily_data WHERE trade_date >= ? AND trade_date <= ?",
                        [lo.date(), max(days).date()])
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(q["d"]))) if not q.empty else pd.DatetimeIndex([])
    out = []
    for d in days:
        i = cal.searchsorted(d) - 1
        out.append(cal[i] if i >= 0 else d)
    return out


def weights_on(code: str, day, members: tuple) -> tuple:
    """({symbol: weight %} for `members` at the close of `day`, info dict).

    info: source file date, asof (the session its weights are for), sessions drifted, exact flag,
    missing members."""
    day = pd.Timestamp(day)
    snaps = snapshots(code)
    if not snaps:
        return {}, {"source": None, "missing": list(members)}
    asofs = list(zip(_sessions_before([fd for fd, _ in snaps]), [fd for fd, _ in snaps], [w for _, w in snaps]))
    # nearest file, the one at or before `day` on a tie
    asof, fd, w = min(asofs, key=lambda x: (abs((x[0] - day).days), x[0] > day))
    have = [s for s in members if s in w]
    miss = [s for s in members if s not in w]
    if not have:
        return {}, {"source": fd, "asof": asof, "drift": 0, "exact": False, "missing": miss}
    allsyms = list(w)
    g, n = _growth(allsyms, asof, day)
    raw = pd.Series(w, dtype=float) * g.reindex(allsyms).fillna(1.0)
    raw = raw / raw.sum() * 100.0                       # weights of the whole index, re-summed
    out = {s: float(raw[s]) for s in have}
    return out, {"source": fd, "asof": asof, "drift": n, "exact": n <= EXACT_DAYS and day >= asofs[0][0],
                 "backwards": day < asof, "missing": miss}
