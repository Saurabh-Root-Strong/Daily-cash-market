"""
BANK NIFTY BY OWNER: Private banks vs PSU banks (index_stance.basket(split="owner")).

Fixed before running (22 Dec 2026). Rows = sessions, 2022-26, near month (next as a check).
  1  Does the futures board's pressure model score the two owner buckets as it scores the size buckets?
     Walk-forward (model refit each January on books known before it): AUC + calibration by band.
  2  How often each owner bucket carries the Bank Nifty future's label; how often Private and PSU sit on
     opposite sides; on those split days, which side the future's label was on (description).
  3  The only claim that could be new: on Bank Nifty LONG/SHORT days, with the future's own pressure
     band held equal, does PSU off-side / Private off-side / an owner split say anything about
       chg10 (label different 10 sessions later), opp10 (the other side within 10),
       fwd5 / fwd10 (Bank Nifty future move, signed by its stance)?
     SE clustered by calendar month. BAR: |t| >= 3 pooled AND both halves (2022-24, 2025-26) |t| >= 2
     with the same sign. 3 signs x 4 outcomes = 12 tests.
  4  FLAT Bank Nifty days: does the side of the owner bucket(s) say the next 5 / 10 sessions? Same bar.

    python scripts/study_bank_owner_split.py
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
from study_index_early_turn import auc, cluster_ols, index_frame, walk_pressure

SYM = "BANKNIFTY"
OUT = Path(__file__).resolve().parents[1] / "data" / "futures_stance"


def owner_series(panel: pd.DataFrame, lat) -> pd.DataFrame:
    """Per date and slot: Private / PSU bucket series, basket in force that day (as the page reads it)."""
    dates = pd.DatetimeIndex(sorted(panel.loc[(panel["symbol"] == SYM) & (panel["slot"] == "all"),
                                              "trade_date"].unique()))
    ver = {}
    for d in dates:
        b = xs.basket(d, SYM, "owner")["buckets"]
        ver.setdefault(tuple((k, tuple(v)) for k, v in b.items()), []).append(d)
    out = []
    for key, ds in ver.items():
        for bn, mem in key:
            for slot in xs.SLOTS:
                s = xs.bucket_series(panel, mem, slot, bn)
                out.append(s[s["trade_date"].isin(ds)])
    print("owner baskets:", [(dict(k), len(v)) for k, v in ver.items()])
    return pd.concat(out, ignore_index=True)


def pressure_check(panel: pd.DataFrame, ser: pd.DataFrame) -> None:
    pf = pd.concat([fs.pressure_frame(g) for _, g in ser.groupby(["symbol", "slot"])], ignore_index=True)
    sc = []
    for y in sorted(pf["trade_date"].dt.year.unique())[1:]:
        model, _ = fs.pressure_model(panel, pd.Timestamp(y, 1, 1) - pd.Timedelta(days=1))
        if model is None:
            continue
        m = (pf["trade_date"].dt.year == y) & pf["stance"].isin(["long", "short"]) & pf["surv"].notna()
        f = pf[m & pf[["lhead", "slope", "oi_back"]].notna().all(axis=1)]
        x = np.column_stack([np.ones(len(f)), f[["lhead", "slope", "oi_back"]].to_numpy(float)])
        sc.append(f.assign(p=1 / (1 + np.exp(-np.clip(x @ model, -30, 30)))))
    sc = pd.concat(sc)
    print(f"\n1 · pressure on owner buckets: rows {len(sc):,}, base {sc['surv'].mean():.3f}, "
          f"AUC {auc(sc['surv'], sc['p']):.3f}")
    for (b, slot), q in sc.groupby(["symbol", "slot"]):
        print(f"    {b:13s} {slot:5s} n {len(q):5d} AUC {auc(q['surv'], q['p']):.3f} base {q['surv'].mean():.2f}")
    sc["band"] = sc["p"].map(fs.press_word)
    for w, g in sc.groupby("band"):
        print(f"    {w:14s} {g['p'].mean():.2f} -> {g['surv'].mean():.2f} ({len(g)})")
    near = ser[(ser["slot"] == "near") & (ser["stance"] != "no data")]
    for b, s in near.groupby("symbol"):
        ch = (s["stance"] != s["stance"].shift()).sum()
        yrs = (s["trade_date"].iloc[-1] - s["trade_date"].iloc[0]).days / 365.25
        print(f"    {b}: label changes per year {ch / yrs:.0f}")
    w = ser.pivot_table(index=["symbol", "trade_date"], columns="slot", values="stance", aggfunc="first").dropna()
    w = w[(w["near"] != "no data") & (w["next"] != "no data")]
    print(f"    near == next: {(w['near'] == w['next']).mean():.1%}")


def frame(panel: pd.DataFrame, ser: pd.DataFrame) -> pd.DataFrame:
    a = index_frame(panel, SYM)
    a["press"] = walk_pressure(panel, a)
    near = ser[ser["slot"] == "near"].pivot_table(index="trade_date", columns="symbol", values="stance",
                                                    aggfunc="first")
    a = a.merge(near.rename(columns={xs.PVT: "pvt", xs.PSU: "psu"}), left_on="trade_date",
                right_index=True, how="left")
    side = {"long", "short", "flat"}
    d = a["stance"].map({"long": 1.0, "short": -1.0})
    a["d"] = d
    for c in ("pvt", "psu"):
        a[f"{c}_off"] = np.where(a[c].isin(side), (a[c] != a["stance"]).astype(float), np.nan)
    a["split"] = np.where(a["pvt"].isin(side) & a["psu"].isin(side),
                          (((a["pvt"] == "long") & (a["psu"] == "short"))
                           | ((a["pvt"] == "short") & (a["psu"] == "long"))).astype(float), np.nan)
    st = a["stance"].to_numpy()
    n = len(a)
    opp10 = np.full(n, np.nan)
    for i in range(n):
        if i + fs.PRESS_H < n and st[i] in ("long", "short"):
            opp10[i] = float((st[i + 1:i + 1 + fs.PRESS_H] == ("short" if st[i] == "long" else "long")).any())
    a["opp10"], a["chg10"] = opp10, 1.0 - a["surv"]
    r = a["ret1"].astype(float).fillna(0.0)
    for h in (5, 10):
        f = r[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
        f[a.index >= n - h] = np.nan
        a[f"raw{h}"] = f
        a[f"fwd{h}"] = f * d
    a["month"] = a["trade_date"].dt.to_period("M").astype(str)
    a["half"] = np.where(a["trade_date"] < pd.Timestamp(2025, 1, 1), "2022-24", "2025-26")
    return a


def agreement(a: pd.DataFrame) -> None:
    print("\n2 · owner buckets vs the Bank Nifty future (all months)")
    ok = a[a["stance"].isin(["long", "short", "flat"])]
    for c in ("pvt", "psu"):
        j = ok[ok[c].isin(["long", "short", "flat"])]
        opp = ((j[c] == "long") & (j["stance"] == "short")) | ((j[c] == "short") & (j["stance"] == "long"))
        print(f"    {c}: same label {(j[c] == j['stance']).mean():.1%}, opposite {opp.mean():.1%} (n {len(j)})")
    j = ok.dropna(subset=["split"])
    print(f"    Private vs PSU: same {(j['pvt'] == j['psu']).mean():.1%}, opposite sides {j['split'].mean():.1%} "
          f"(n {len(j)})")
    s = j[j["split"] == 1]
    if len(s):
        print(f"    on the {len(s)} split days the future read: with Private {(s['stance'] == s['pvt']).mean():.0%}, "
              f"with PSU {(s['stance'] == s['psu']).mean():.0%}, FLAT {(s['stance'] == 'flat').mean():.0%}")


def _t(df, y, on, bands):
    X = np.column_stack([np.ones(len(df)), on] + ([bands] if bands is not None else []))
    b, se, _ = cluster_ols(df[y].to_numpy(float), X, df["month"].to_numpy())
    return b[1], b[1] / se[1]


def tests(a: pd.DataFrame) -> list:
    print("\n3 · Bank Nifty LONG/SHORT days, pressure band held equal, SE by month "
          "(bar: |t|>=3 pooled, both halves |t|>=2 same sign)")
    df = a[a["stance"].isin(["long", "short"])].dropna(subset=["press"]).copy()
    df["band"] = pd.cut(df["press"], [0, .5, .65, .8, 1.01], labels=False)
    passed = []
    for s in ("psu_off", "pvt_off", "split"):
        q = df.dropna(subset=[s])
        line = f"    {s:8s} on {q[s].mean():5.1%} n {len(q):4d}"
        for y in ("chg10", "opp10", "fwd5", "fwd10"):
            qq = q.dropna(subset=[y])
            bd = pd.get_dummies(qq["band"], prefix="b", drop_first=True).astype(float).to_numpy()
            b, t = _t(qq, y, qq[s].to_numpy(float), bd)
            hs = []
            for h, g in qq.groupby("half"):
                gd = pd.get_dummies(g["band"], prefix="b", drop_first=True).astype(float).to_numpy()
                hs.append(_t(g, y, g[s].to_numpy(float), gd)[1])
            k = 100 if y.startswith("fwd") else 1
            ok = abs(t) >= 3 and all(abs(x) >= 2 and np.sign(x) == np.sign(t) for x in hs)
            passed += [(s, y)] if ok else []
            line += f" | {y} {b * k:+.3f} t {t:+.2f} ({hs[0]:+.1f}/{hs[1] if len(hs) > 1 else np.nan:+.1f})" \
                    + (" PASS" if ok else "")
        print(line)
    print("\n4 · Bank Nifty FLAT days: owner bucket side -> next sessions (raw move signed by the bucket side)")
    fl = a[a["stance"] == "flat"].copy()
    for c in ("pvt", "psu"):
        q = fl[fl[c].isin(["long", "short"])].copy()
        sd = q[c].map({"long": 1.0, "short": -1.0}).to_numpy()
        line = f"    {c} side   n {len(q):4d}"
        for h in (5, 10):
            qq = q.assign(y=q[f"raw{h}"] * sd).dropna(subset=["y"])
            bb, se, _ = cluster_ols(qq["y"].to_numpy(float), np.ones((len(qq), 1)), qq["month"].to_numpy())
            hs = []
            for _, g in qq.groupby("half"):
                b2, s2, _ = cluster_ols(g["y"].to_numpy(float), np.ones((len(g), 1)), g["month"].to_numpy())
                hs.append(b2[0] / s2[0])
            t = bb[0] / se[0]
            ok = abs(t) >= 3 and all(abs(x) >= 2 and np.sign(x) == np.sign(t) for x in hs)
            passed += [(c, f"flat{h}")] if ok else []
            line += f" | fwd{h} {bb[0] * 100:+.3f}% t {t:+.2f} ({'/'.join(f'{x:+.1f}' for x in hs)})" \
                    + (" PASS" if ok else "")
        print(line)
    return passed


def main() -> None:
    lat = fs.latest_session()
    panel = fs.get_panel(lat)
    print("not in either owner list:", xs.owner_unknown(lat))
    ser = owner_series(panel, lat)
    pressure_check(panel, ser)
    a = frame(panel, ser)
    agreement(a)
    passed = tests(a)
    print(f"\nPASSED: {passed or 'nothing'}")
    a.to_parquet(OUT / "bank_owner_frame.parquet")


if __name__ == "__main__":
    main()
