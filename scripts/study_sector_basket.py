"""
F&O SECTORS: is a sector's top-10 F&O basket a fair stand-in for the sector index? (sector_index.py)

Fixed before running (22 Dec 2026). Re-run after the audit: the All row is NSE-weighted, cuts sticky. Sessions 2023-01 .. 2026-12, near month (next as a check).
Basket = TODAY's top-10 F&O members applied backwards (NSE's weights feed is saved from 22 Dec 2026 only),
each member read only on sessions it had futures. So membership carries hindsight: the names are the ones
that are big and in F&O NOW. Read every number below as an upper bound on how well it tracks.

  1  PRESSURE on the sector buckets (All k, Top, Next, Rest): walk-forward, the futures board's model refit
     each January on books known before it. AUC + calibration by band, as for Nifty's buckets.
  2  TRACKING: the same trend rule (21-session move, z against its own year, +-0.25 dead band) run on the REAL
     sector index's closes (index_data); share of sessions the basket's near label = the index label, and
     share on the OPPOSITE side (long vs short).

    python scripts/study_sector_basket.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import sector_index as si
from src.data.repository import query_dataframe
from study_index_early_turn import auc

FROM = pd.Timestamp("2023-01-01")
DB_NAME = {"S_IT": "Nifty IT", "S_PVTBANK": "Nifty Private Bank", "S_PSUBANK": "Nifty PSU Bank",
           "S_AUTO": "Nifty Auto", "S_PHARMA": "Nifty Pharma", "S_HEALTH": "Nifty Healthcare Index",
           "S_FMCG": "Nifty FMCG", "S_METAL": "Nifty Metal", "S_REALTY": "Nifty Realty",
           "S_ENERGY": "Nifty Energy", "S_OILGAS": "Nifty Oil & Gas", "S_INFRA": "Nifty Infrastructure",
           "S_CONSDUR": "Nifty Consumer Durables", "S_CONSUMP": "Nifty India Consumption",
           "S_CAPMKT": "Nifty Capital Markets", "S_DEFENCE": "Nifty India Defence", "S_CHEM": "Nifty Chemicals",
           "S_CEMENT": "Nifty Cement", "S_PSE": "Nifty PSE", "S_CPSE": "Nifty CPSE", "S_COMMOD": "Nifty Commodities"}


def index_labels(name: str) -> pd.DataFrame:
    q = query_dataframe("SELECT trade_date, close_val FROM index_data WHERE index_name = ? ORDER BY trade_date",
                        [name])
    if q.empty:
        return q
    q["trade_date"] = pd.to_datetime(q["trade_date"])
    r = q["close_val"].astype(float).pct_change()
    r[(r.abs() > 0.2)] = np.nan                                         # a bad print is not a move
    mom = r.rolling(fs.MOM_N, min_periods=fs.MOM_MIN).sum()
    z = (mom - mom.rolling(fs.Z_WIN, min_periods=fs.Z_MIN).mean()) / mom.rolling(fs.Z_WIN, min_periods=fs.Z_MIN).std()
    q["ix"] = np.where(z.isna(), "no data", np.where(z.abs() < fs.DEAD, "flat", np.where(z > 0, "long", "short")))
    return q[["trade_date", "ix"]]


def main() -> None:
    panel = fs.get_panel()
    day = panel["trade_date"].max()
    ser, track = [], []
    names = set(query_dataframe("SELECT DISTINCT index_name FROM index_data")["index_name"])
    for code in si.SECTORS:
        m = si.meta(code, day)
        b = m.get("buckets") or {}
        if not b:
            print(f"{si.name(code):26s} not read: {m.get('error')}")
            continue
        for bn, mem in b.items():
            for slot in xs.SLOTS:
                s = xs.bucket_series(panel, tuple(mem), slot, f"{code}|{bn}", (m.get("cap") or {}).get(bn))
                ser.append(s)
        dbn = DB_NAME.get(code)
        if dbn not in names:
            print(f"{si.name(code):26s} no index closes ({dbn})")
            continue
        alln = si.all_label(m)
        s = xs.bucket_series(panel, tuple(b[alln]), "near", alln, (m.get("cap") or {}).get(alln))
        j = s[["trade_date", "stance"]].merge(index_labels(dbn), on="trade_date")
        j = j[(j["trade_date"] >= FROM) & (j["stance"] != "no data") & (j["ix"] != "no data")]
        if j.empty:
            continue
        same = (j["stance"] == j["ix"]).mean()
        opp = (((j["stance"] == "long") & (j["ix"] == "short")) | ((j["stance"] == "short") & (j["ix"] == "long"))).mean()
        track.append({"code": code, "n": len(j), "same": same, "opp": opp, "cov": m.get("coverage")})
        print(f"{si.name(code):26s} n {len(j):4d} same {same:.1%} opposite {opp:.1%} cover {m.get('coverage'):.0f}%")
    t = pd.DataFrame(track)
    w = t["n"] / t["n"].sum()
    print(f"\nTRACKING pooled: same {np.sum(w * t['same']):.1%}, opposite {np.sum(w * t['opp']):.1%}; "
          f"worst same {t['same'].min():.1%} ({t.loc[t['same'].idxmin(), 'code']}), corr(cover, same) "
          f"{np.corrcoef(t['cov'], t['same'])[0, 1]:+.2f}")

    ser = pd.concat(ser, ignore_index=True)
    ser = ser[ser["trade_date"] >= FROM - pd.Timedelta(days=400)]
    pf = pd.concat([fs.pressure_frame(g) for _, g in ser.groupby(["symbol", "slot"])], ignore_index=True)
    sc = []
    for y in sorted(pf["trade_date"].dt.year.unique()):
        if pd.Timestamp(y, 1, 1) < FROM:
            continue
        model, _ = fs.pressure_model(panel, pd.Timestamp(y, 1, 1) - pd.Timedelta(days=1))
        if model is None:
            continue
        m = (pf["trade_date"].dt.year == y) & pf["stance"].isin(["long", "short"]) & pf["surv"].notna()
        f = pf[m & pf[["lhead", "slope", "oi_back"]].notna().all(axis=1)]
        x = np.column_stack([np.ones(len(f)), f[["lhead", "slope", "oi_back"]].to_numpy(float)])
        sc.append(f.assign(p=1 / (1 + np.exp(-np.clip(x @ model, -30, 30)))))
    sc = pd.concat(sc)
    sc["kind"] = sc["symbol"].str.split("|").str[1].str.split(" ").str[0]
    print(f"\nPRESSURE walk-forward: rows {len(sc):,}, base {sc['surv'].mean():.3f}, AUC {auc(sc['surv'], sc['p']):.3f}")
    for k, q in sc.groupby("kind"):
        print(f"    {k:5s} n {len(q):6d} AUC {auc(q['surv'], q['p']):.3f}")
    for h, q in sc.groupby(sc["trade_date"].dt.year >= 2025):
        print(f"    {'2025-26' if h else '2023-24'} AUC {auc(q['surv'], q['p']):.3f}")
    sc["band"] = sc["p"].map(fs.press_word)
    for wd, g in sc.groupby("band"):
        print(f"    {wd:14s} {g['p'].mean():.2f} -> {g['surv'].mean():.2f} ({len(g)})")
    near = ser[(ser["slot"] == "near") & (ser["stance"] != "no data") & (ser["trade_date"] >= FROM)]
    ch = [(s["stance"] != s["stance"].shift()).sum() / max(0.5, (s["trade_date"].iloc[-1] - s["trade_date"].iloc[0]).days / 365.25)
          for _, s in near.groupby("symbol")]
    print(f"    label changes per year (median basket): {np.median(ch):.0f}")
    wd = ser[ser["trade_date"] >= FROM].pivot_table(index=["symbol", "trade_date"], columns="slot", values="stance",
                                                    aggfunc="first").dropna()
    wd = wd[(wd["near"] != "no data") & (wd["next"] != "no data")]
    print(f"    near == next: {(wd['near'] == wd['next']).mean():.1%}")


if __name__ == "__main__":
    main()
