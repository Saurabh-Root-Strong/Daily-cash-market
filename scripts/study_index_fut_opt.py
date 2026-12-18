"""Index futures stance x options 'Positions say' on the same contract month (pre-registered 18 Dec 2026).

Question: on an index-day, the futures month reads LONG / SHORT / FLAT (futures_stance) and the same
month's options read BULLISH / BEARISH / BALANCED (options_stance.expiry_read). Does it matter whether
they AGREE?

Pre-registered before any outcome was looked at:
  rows      index x day x slot (near / next / far), joined on symbol + day + expiry; QUIET / no data dropped
  outcomes  (a) rolled futures return over the next 5 and 10 sessions, signed by the futures side
            (b) the futures stance still the same 10 sessions later (pressure's own target)
  test      trend days only (futures LONG or SHORT): dummies agree (options on the same side) and
            oppose (options on the other side), BALANCED the base; (b) also controls lhead, slope,
            oi_back (the pressure model's features). OLS, standard errors clustered by calendar month.
            FLAT days: options side -> next 5/10 sessions' return.
  bar       |t| >= 3 AND both halves (split at the median date) same sign with |t| >= 2.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analytics import futures_stance as fs  # noqa: E402

IDX = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"]
SIDE_F = {"long": 1, "short": -1, "flat": 0}
SIDE_O = {"bullish": 1, "bearish": -1, "balanced": 0}


def ols_cl(y, X, groups):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = XtXi @ meat @ XtXi * G / max(G - 1, 1)
    return b, b / np.sqrt(np.diag(V))


def frame() -> pd.DataFrame:
    p = pd.read_parquet(sorted(glob.glob(str(ROOT / "data/futures_stance/panel_*.parquet")))[-1])
    p = p[p["symbol"].isin(IDX)].copy()
    pf = fs.pressure_frame(p)
    p = p.join(pf[["lhead", "slope", "oi_back", "surv"]])
    # rolled forward return from the 'all' slot (a trader rolling the front month)
    a = p[p["slot"] == "all"].sort_values(["symbol", "trade_date"])[["symbol", "trade_date", "ret1"]].copy()
    g = a.groupby("symbol")["ret1"]
    for h in (5, 10):
        a[f"f{h}"] = sum(g.shift(-k) for k in range(1, h + 1))
    p = p[p["slot"].isin(["near", "next", "far"])].merge(a[["symbol", "trade_date", "f5", "f10"]],
                                                          on=["symbol", "trade_date"], how="left")
    o = pd.read_parquet(ROOT / "data/options_stance/study_rows.parquet")
    o = o[o["slot"].isin(["near", "next", "far"]) & o["stance"].isin(SIDE_O)]
    o = o.rename(columns={"day": "trade_date", "stance": "ostance"})[["symbol", "trade_date", "expiry", "ostance"]]
    p["expiry"] = pd.to_datetime(p["expiry"]).dt.normalize()
    o["expiry"] = pd.to_datetime(o["expiry"]).dt.normalize()
    j = p.merge(o, on=["symbol", "trade_date", "expiry"], how="inner")
    j["fd"] = j["stance"].astype(object).map(SIDE_F)
    j["od"] = j["ostance"].map(SIDE_O)
    j["month"] = j["trade_date"].dt.to_period("M").astype(str)
    return j.dropna(subset=["fd"])


def report(j: pd.DataFrame) -> None:
    print(f"rows {len(j):,}  index-days {j[['symbol', 'trade_date']].drop_duplicates().shape[0]:,}  "
          f"{j.trade_date.min():%d %b %Y} .. {j.trade_date.max():%d %b %Y}")
    print("\nagreement table (rows = futures, cols = options), share of rows:")
    print((pd.crosstab(j["stance"], j["ostance"], normalize="all") * 100).round(1))
    t = j[j["fd"] != 0].copy()
    t["agree"] = (t["od"] == t["fd"]).astype(float)
    t["oppose"] = (t["od"] == -t["fd"]).astype(float)
    mid = t["trade_date"].median()
    print(f"\ntrend days {len(t):,}: agree {t.agree.mean():.1%}, oppose {t.oppose.mean():.1%}")
    tests = []
    for name, y, extra in [("ret5 signed", "f5", []), ("ret10 signed", "f10", []),
                           ("stance held 10", "surv", ["lhead", "slope", "oi_back"])]:
        d = t.dropna(subset=[y] + extra).copy()
        if y != "surv":
            d[y] = d[y] * d["fd"] * 100
        cols = ["agree", "oppose"] + extra
        res = {}
        for lab, part in [("all", d), ("H1", d[d.trade_date <= mid]), ("H2", d[d.trade_date > mid])]:
            b, tt = ols_cl(part[y].values, part[cols].values, part["month"].values)
            res[lab] = (b[1], tt[1], b[2], tt[2])
        for k, nm in ((0, "agree"), (2, "oppose")):
            a_, h1, h2 = res["all"], res["H1"], res["H2"]
            ok = abs(a_[k + 1]) >= 3 and np.sign(h1[k + 1]) == np.sign(h2[k + 1]) == np.sign(a_[k + 1]) \
                and min(abs(h1[k + 1]), abs(h2[k + 1])) >= 2
            tests.append((name, nm, a_[k], a_[k + 1], h1[k + 1], h2[k + 1], ok, len(d)))
        if y != "surv":
            print(f"  {name}: mean by options word — " + ", ".join(
                f"{w} {d.loc[d.od * d.fd == s, y].mean():+.2f}% (n {int((d.od * d.fd == s).sum())})"
                for w, s in (("agree", 1), ("balanced", 0), ("oppose", -1))))
        else:
            print(f"  {name}: share held — " + ", ".join(
                f"{w} {d.loc[d.od * d.fd == s, y].mean():.1%}" for w, s in (("agree", 1), ("balanced", 0), ("oppose", -1))))
    f = j[j["fd"] == 0].dropna(subset=["f5", "f10"])
    for y in ("f5", "f10"):
        fm = f[f.od != 0]
        b, tt = ols_cl(fm[y].values * 100, fm[["od"]].values.astype(float), fm["month"].values)
        h = [ols_cl(q[y].values * 100, q[["od"]].values.astype(float), q["month"].values)[1][1]
             for q in (fm[fm.trade_date <= mid], fm[fm.trade_date > mid])]
        ok = abs(tt[1]) >= 3 and np.sign(h[0]) == np.sign(h[1]) == np.sign(tt[1]) and min(map(abs, h)) >= 2
        tests.append((f"FLAT days {y}", "options side", b[1], tt[1], h[0], h[1], ok, len(fm)))
    print("\n test                 term          coef     t    H1    H2  pass   n")
    for r in tests:
        print(f" {r[0]:<20} {r[1]:<12} {r[2]:+7.3f} {r[3]:+5.2f} {r[4]:+5.2f} {r[5]:+5.2f}  {'YES' if r[6] else 'no ':3} {r[7]:,}")


if __name__ == "__main__":
    report(frame())
