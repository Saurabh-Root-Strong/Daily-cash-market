"""
Does the futures board's pressure model score the Nifty BUCKET series (Top 10 / Next 10 / Rest 30,
near and next month, equal-weight synthetic) as well as it scores single books?

Walk-forward: refit the model each January on everything known before it (fs.pressure_model), score
the bucket rows of that year. Reports AUC, calibration by band, and how often near and next agree.
Also: bucket stance vs the Nifty future's own stance (sanity: Top 10 should track the index).

    python scripts/study_index_stance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs


def auc(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    lat = fs.latest_session()
    panel = fs.get_panel(lat)
    meta = xs.basket(lat)
    print("basket", meta.get("source"))
    series = []
    for b, mem in meta["buckets"].items():
        for slot in xs.SLOTS:
            s = xs.bucket_series(panel, tuple(mem), slot, b)
            series.append(s)
    allb = pd.concat(series, ignore_index=True)
    pf = fs.pressure_frame(allb)
    years = sorted(pd.to_datetime(allb["trade_date"]).dt.year.unique())
    scored = []
    for y in years[1:]:
        jan = pd.Timestamp(y, 1, 1)
        model, n = fs.pressure_model(panel, jan - pd.Timedelta(days=1))
        if model is None:
            continue
        m = (pf["trade_date"] >= jan) & (pf["trade_date"] < pd.Timestamp(y + 1, 1, 1)) \
            & pf["stance"].isin(["long", "short"]) & pf["surv"].notna()
        f = pf[m & pf[["lhead", "slope", "oi_back"]].notna().all(axis=1)]
        x = np.column_stack([np.ones(len(f)), f[["lhead", "slope", "oi_back"]].to_numpy()])
        scored.append(f.assign(p=1 / (1 + np.exp(-np.clip(x @ model, -30, 30)))))
    sc = pd.concat(scored)
    print(f"\nrows scored {len(sc):,}, base survival {sc['surv'].mean():.3f}, AUC {auc(sc['surv'], sc['p']):.3f}")
    for b in sc["symbol"].unique():
        for slot in xs.SLOTS:
            q = sc[(sc["symbol"] == b) & (sc["slot"] == slot)]
            print(f"  {b:8s} {slot:5s} n {len(q):5d}  AUC {auc(q['surv'], q['p']):.3f}  base {q['surv'].mean():.2f}")
    sc["band"] = sc["p"].map(fs.press_word)
    print("\nband  predicted -> realised  (n)")
    for w, g in sc.groupby("band"):
        print(f"  {w:14s} {g['p'].mean():.2f} -> {g['surv'].mean():.2f}  ({len(g)})")
    # runs per year
    for b in meta["buckets"]:
        s = allb[(allb["symbol"] == b) & (allb["slot"] == "near") & (allb["stance"] != "no data")]
        ch = (s["stance"] != s["stance"].shift()).sum()
        yrs = (s["trade_date"].iloc[-1] - s["trade_date"].iloc[0]).days / 365.25
        print(f"{b}: label changes per year {ch / yrs:.0f}")
    # near vs next agreement
    w = allb.pivot_table(index=["symbol", "trade_date"], columns="slot", values="stance", aggfunc="first").dropna()
    print(f"\nnear == next label: {(w['near'] == w['next']).mean():.1%}")
    # vs the Nifty future (all months)
    nf = panel[(panel["symbol"] == "NIFTY") & (panel["slot"] == "all")][["trade_date", "stance"]]
    nf = nf.assign(stance=nf["stance"].astype(object))
    for b in meta["buckets"]:
        s = allb[(allb["symbol"] == b) & (allb["slot"] == "near")][["trade_date", "stance"]]
        j = s.merge(nf, on="trade_date", suffixes=("", "_nifty"))
        j = j[(j["stance"] != "no data") & (j["stance_nifty"] != "no data")]
        opp = ((j["stance"] == "long") & (j["stance_nifty"] == "short")) | \
              ((j["stance"] == "short") & (j["stance_nifty"] == "long"))
        print(f"{b} near vs NIFTY future: same {(j['stance'] == j['stance_nifty']).mean():.1%}, opposite {opp.mean():.1%}")


if __name__ == "__main__":
    main()
