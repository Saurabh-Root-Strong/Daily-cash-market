"""
Sector Performance's futures block: does it say anything the row's own trend stance does not, and does it
agree with the F&O sectors tab? Fixed before running (23 Dec 2026). Every 10th session from Jan 2023, that
day's members and weights (point in time).

  A  near stance vs the row's trend stance (cash, every stock of the sector): same / opposite side
  B  near vs next month label
  C  cleanly matching NSE index on the F&O tab (its baskets are today's, applied backwards): same / opposite

RESULT (23 Dec 2026, 99 sessions, 2,376 rows; after renames, pre-F&O cash history and one-day gaps were fixed)
  A same 78.1% / opposite 2.8% (2-3 F&O stocks 68.7% / 5.9%, 10+ 81.1% / 1.8%): mostly repeats the trend stance.
  B same 97.3% / opposite 0.0%.
  C same 83.5% / opposite 2.3%; lowest Financial Services v Capital Markets 65%, Chemicals 69% (12% opposite).
  Labels change as often as the trend stance's (0.16 v 0.18 a sector-day, 40 sessions). Direction of the options
  word: scripts/study_sector_options.py (null).

    python scripts/study_sector_fno.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import sector_fno as sf
from src.analytics import sector_index as si
from src.analytics import sector_stance as sst

SAME = {"IT": "S_IT", "Automobile": "S_AUTO", "Pharma & Healthcare": "S_HEALTH", "FMCG": "S_FMCG",
        "Metals & Mining": "S_METAL", "Realty": "S_REALTY", "Oil & Gas": "S_OILGAS", "Defence": "S_DEFENCE",
        "Chemicals": "S_CHEM", "Cement & Building Materials": "S_CEMENT", "Financial Services": "S_CAPMKT"}


def rate(a: pd.Series, b: pd.Series) -> str:
    ok = ~a.isin(["no data", "None"]) & ~b.isin(["no data", "None"])
    a, b = a[ok], b[ok]
    opp = ((a == "long") & (b == "short")) | ((a == "short") & (b == "long"))
    return f"same {(a == b).mean():.1%} opposite {opp.mean():.1%} (n {len(a):,})"


def main() -> None:
    fut = fs.get_panel(fs.latest_session())
    sec, stocks, _ = sst.get_panel(sst.latest_session())
    names = sst._names()
    fut = fut[fut["inst"].astype(str) == "FUTSTK"]
    days = sorted(set(fut["trade_date"].unique()) & set(sec["trade_date"].unique()))
    days = [d for d in days if d >= pd.Timestamp("2023-01-01")][::-10]
    st = sec.assign(sector=sec["sector"].astype(str), stance=sec["stance"].astype(str)).set_index(
        ["sector", "trade_date"])["stance"]
    tab = {}
    for s, c in SAME.items():
        m = xs.basket(days[0], c)
        a = si.all_label(m)
        x = xs.bucket_series(fut, m["buckets"][a], "near", c, m["cap"][a])
        tab[s] = x.set_index("trade_date")["stance"]
    out = []
    for d in days:
        for s, r in sf.board(fut, d, sf.groups(stocks, d), stocks, names).items():
            out.append(dict(day=d, sector=s, n=len(r["members"]), near=str(r["near"]), next=str(r["next"]),
                            trend=st.get((s, d), "no data"), tab=tab[s].get(d, "no data") if s in tab else "no data"))
    a = pd.DataFrame(out)
    print(f"{len(days)} sessions, {len(a):,} rows")
    print("A near vs trend stance   ", rate(a["near"], a["trend"]))
    for k, g in a.groupby(pd.cut(a["n"], [1, 3, 9, 99])):
        print(f"    {k} F&O stocks      ", rate(g["near"], g["trend"]))
    print("B near vs next           ", rate(a["near"], a["next"]))
    print("C near vs the F&O tab    ", rate(a["near"], a["tab"]))
    for k, g in a[a["sector"].isin(SAME)].groupby("sector"):
        print(f"    {k:28s}", rate(g["near"], g["tab"]))
    last = a[a["day"] == days[0]]
    print(last.drop(columns="day").to_string(index=False))


if __name__ == "__main__":
    main()
