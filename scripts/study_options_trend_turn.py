"""Do option positions give EARLY signs that a futures trend is turning? (16 Dec 2026)

Pre-registered before any outcome was looked at.

Trend = the Futures Analysis stance (whole book, slot 'all'): z of the 21-session move against its
own year, LONG / SHORT, FLAT inside |z| < 0.25. Only LONG and SHORT days are asked "is it turning?".
d = +1 on LONG, -1 on SHORT. Every feature is signed so that POSITIVE = options lean AGAINST the trend.

Options features (from the Options Analysis table's own reads, data/options_stance/lean_*.parquet
and study_rows*.parquet, every contract of the book):
  F1 opp_word   the whole book's 5-session word is the opposite side (bearish on LONG)
  F2 flow_ag    -d x the book's 5-session net share (helping - pushing)
  F3 early      opp_word while the 5-session PRICE still moved with the trend: positions turned first
  F4 skew_ag    d x 5-session change in near-month skew (puts getting dearer on a LONG trend)
  F5 iv_up      5-session change in log near-month ATM IV (any trend: fear rising)
  F6 pcr_ag     -d x 5-session change in the book's PCR (textbook: falling PCR = bearish)
Outcomes (only what happened AFTER the evening):
  O1 leave10    the stance 10 sessions on is no longer the same (the Futures 'pressure' outcome)
  O2 flip10     ... and it is the opposite side (LONG -> SHORT)
  O3 cont5/10/21  d x the forward futures return (roll-free), stocks net of the same day's other
               stocks: positive = the trend carried on
Controls (what the futures board already knows): lhead (distance of |z| past the flat zone),
slope (z change over 10 sessions toward the trend), d x 5-session return, 21-session volatility.

Test: OLS with month-clustered standard errors (outcomes overlap day to day), each feature alone
on the controls. A feature is an EARLY WARNING only if t >= 3 pooled in the warning direction
(more leaving / less continuation), the same sign at t >= 2 in BOTH halves (2023-24, 2025-26),
and for O1 it lifts walk-forward AUC (fit on earlier years only) by >= 0.01.

    venv\\Scripts\\python scripts/study_options_trend_turn.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
from datetime import date  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analytics import futures_stance as fs  # noqa: E402
from src.analytics import options_stance as osn  # noqa: E402

RENAME = {"TATAMOTORS": "TMPV"}
H = 10
FEATS = ["opp_word", "flow_ag", "early", "skew_ag", "iv_up", "pcr_ag"]
CTRL0 = ["lhead", "slope", "r5_with", "vol21"]
# + the window's mechanics: the 21-session stance flips when old returns LEAVE the window; 'drop' =
# the returns that leave it over the next 10 sessions (t-20..t-11), known today. Added after the first
# pass showed flow_ag moving the label but not the price (stated here, not hidden).
CTRL = CTRL0 + ["drop_with", "r10_with"]
WARN = {"leave10": +1, "flip10": +1, "cont5": -1, "cont10": -1, "cont21": -1, "raw10": -1}


def futures_side(end=date(2026, 12, 15)) -> pd.DataFrame:
    p = fs.get_panel(end)
    a = p[p["slot"] == "all"].sort_values(["symbol", "trade_date"]).copy()
    for c in ("symbol", "inst", "stance"):
        a[c] = a[c].astype(object)
    g = a.groupby("symbol", sort=False)
    a["d"] = a["stance"].map({"long": 1.0, "short": -1.0})
    span = (a["trade_date"] - g["trade_date"].shift(H)).dt.days
    a["slope"] = ((a["z"] - g["z"].shift(H)) * a["d"]).where(span <= fs.STALE_DAYS)
    a["lhead"] = np.log1p((a["z"].abs() - fs.DEAD).clip(0, 6))
    fut = g["stance"].shift(-H)
    fspan = (g["trade_date"].shift(-H) - a["trade_date"]).dt.days
    ok = fut.notna() & (fspan <= fs.STALE_DAYS)
    a["leave10"] = np.where(ok, (fut != a["stance"]).astype(float), np.nan)
    opp = a["stance"].map({"long": "short", "short": "long"})
    a["flip10"] = np.where(ok, (fut == opp).astype(float), np.nan)
    r = a["ret1"].astype(float)
    for k in (5, 10, 21):
        f = sum(g["ret1"].shift(-i).astype(float) for i in range(1, k + 1))
        kspan = (g["trade_date"].shift(-k) - a["trade_date"]).dt.days
        a[f"f{k}"] = f.where(kspan <= 2 * k + 14)
    a["fr5"] = r.groupby(a["symbol"]).transform(lambda s: s.rolling(5, min_periods=5).sum())
    a["fr10"] = r.groupby(a["symbol"]).transform(lambda s: s.rolling(10, min_periods=8).sum())
    a["fdrop"] = r.groupby(a["symbol"]).transform(lambda s: s.shift(11).rolling(10, min_periods=8).sum())
    return a[["symbol", "inst", "trade_date", "stance", "d", "z", "slope", "lhead", "leave10", "flip10",
              "f5", "f10", "f21", "fr5", "fr10", "fdrop", "vol21"]]


def options_side(inst: str) -> pd.DataFrame:
    lf = pd.read_parquet(osn.lean_file(inst))
    rows = pd.read_parquet(osn._study_dir() / ("study_rows_stk.parquet" if inst == "OPTSTK" else "study_rows.parquet"))
    rows["day"] = pd.to_datetime(rows["day"])
    near = rows[rows["left"] >= 3].sort_values(["symbol", "day", "left"]).drop_duplicates(["symbol", "day"])
    near = near[["symbol", "day", "skew", "iv"]].rename(columns={"iv": "iv_near"})
    book = rows.groupby(["symbol", "day"]).agg(co=("call_oi", "sum"), po=("put_oi", "sum")).reset_index()
    book["pcr_book"] = book["po"] / book["co"].where(book["co"] > 0)
    o = lf.merge(near, on=["symbol", "day"], how="left").merge(book[["symbol", "day", "pcr_book"]],
                                                                 on=["symbol", "day"], how="left")
    o = o.sort_values(["symbol", "day"])
    g = o.groupby("symbol", sort=False)
    span = (o["day"] - g["day"].shift(5)).dt.days
    ok = span <= 21
    o["d_skew5"] = (o["skew"] - g["skew"].shift(5)).where(ok)
    o["d_iv5"] = (np.log(o["iv_near"]) - np.log(g["iv_near"].shift(5))).where(ok)
    o["d_pcr5"] = (o["pcr_book"] - g["pcr_book"].shift(5)).where(ok)
    o["symbol"] = o["symbol"].replace(RENAME)
    return o.rename(columns={"day": "trade_date"})


def assemble(inst: str) -> pd.DataFrame:
    fut = futures_side()
    o = options_side(inst)
    x = o.merge(fut, on=["symbol", "trade_date"], how="inner")
    x = x[x["d"].notna()].copy()
    side = x["word"].map(osn.LEAN_SIDE).fillna(0)
    x["opp_word"] = (side == -x["d"]).astype(float)
    x["flow_ag"] = -x["d"] * x["flow"]
    x["r5_with"] = x["d"] * x["fr5"]
    x["r10_with"] = x["d"] * x["fr10"]
    x["drop_with"] = x["d"] * x["fdrop"]
    x["raw10"] = x["d"] * x["f10"]
    x["early"] = ((x["opp_word"] == 1) & (x["r5_with"] > 0)).astype(float)
    x["skew_ag"] = x["d"] * x["d_skew5"]
    x["iv_up"] = x["d_iv5"]
    x["pcr_ag"] = -x["d"] * x["d_pcr5"]
    # forward returns net of the same day's other books of the kind (market days move them all)
    for k in (5, 10, 21):
        net = x[f"f{k}"] - x.groupby("trade_date")[f"f{k}"].transform("mean") if inst == "OPTSTK" else x[f"f{k}"]
        x[f"cont{k}"] = x["d"] * net
    x["month"] = x["trade_date"].dt.to_period("M")
    return x


def ols_cluster(y: np.ndarray, X: np.ndarray, cl: np.ndarray) -> tuple:
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cl):
        m = cl == c
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    G = len(np.unique(cl))
    V = XtX @ meat @ XtX * G / max(G - 1, 1)
    return b, np.sqrt(np.diag(V))


def zs(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0


def test(x: pd.DataFrame, feat: str, out: str, ctrl=None) -> tuple:
    ctrl = CTRL if ctrl is None else ctrl
    z = x.dropna(subset=[feat, out] + CTRL)
    if len(z) < 300 or z[feat].std() == 0:
        return np.nan, np.nan, 0
    X = np.column_stack([np.ones(len(z)), zs(z[feat])] + [zs(z[c]) for c in ctrl])
    b, se = ols_cluster(z[out].to_numpy(float), X, z["month"].astype(str).to_numpy())
    return b[1], b[1] / se[1], len(z)


def auc(y, p) -> float:
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def wf_auc(x: pd.DataFrame, feat: str) -> tuple:
    z = x.dropna(subset=[feat, "leave10"] + CTRL)
    yrs = sorted(z["trade_date"].dt.year.unique())
    base, plus = [], []
    for y in yrs[1:]:
        tr, te = z[z.trade_date.dt.year < y], z[z.trade_date.dt.year == y]
        if len(tr) < 500 or len(te) < 200:
            continue
        for cols, keep in ((CTRL, base), (CTRL + [feat], plus)):
            mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
            Xtr = ((tr[cols] - mu) / sd).to_numpy()                  # logit_fit adds the intercept
            Xte = np.column_stack([np.ones(len(te)), ((te[cols] - mu) / sd).to_numpy()])
            w = fs.logit_fit(Xtr, tr["leave10"].to_numpy(float))
            keep.append((auc(te["leave10"].to_numpy(int), Xte @ w), len(te)))
    if not base:
        return np.nan, np.nan
    wa = lambda L: sum(a * n for a, n in L) / sum(n for _, n in L)   # noqa: E731
    return wa(base), wa(plus)


def main():
    for inst in ("OPTSTK", "OPTIDX"):
        x = assemble(inst)
        print(f"\n================ {inst}: {len(x):,} trend days (LONG/SHORT), {x.symbol.nunique()} books, "
              f"{x.trade_date.min():%Y-%m-%d} .. {x.trade_date.max():%Y-%m-%d}")
        print("stance mix:", x["stance"].value_counts().to_dict(),
              "| leave10 base", round(x["leave10"].mean(), 3), "flip10 base", round(x["flip10"].mean(), 3))
        print("feature coverage:", {f: round(x[f].notna().mean(), 2) for f in FEATS},
              "| opp_word share", round(x["opp_word"].mean(), 3), "early share", round(x["early"].mean(), 3))
        h1 = x["trade_date"] < "2025-01-01"
        print(f"{'feature':9s} {'outcome':8s}  {'t (first controls)':>18s}  {'beta':>8s} {'t':>6s}  {'H1 t':>6s} {'H2 t':>6s}   n     verdict")
        for f in FEATS:
            for out in WARN:
                _, t0, _ = test(x, f, out, CTRL0)
                b, t, n = test(x, f, out)
                _, t1, _ = test(x[h1], f, out)
                _, t2, _ = test(x[~h1], f, out)
                w = WARN[out]
                ok = (np.isfinite(t) and t * w >= 3 and np.isfinite(t1) and t1 * w >= 2 and np.isfinite(t2) and t2 * w >= 2)
                print(f"{f:9s} {out:8s}  {t0:+18.2f}  {b:+8.4f} {t:+6.2f}  {t1:+6.2f} {t2:+6.2f}  {n:6,}  {'EARLY WARNING' if ok else ''}")
        print("walk-forward AUC of leave10 (controls only -> + feature):")
        for f in FEATS:
            a0, a1 = wf_auc(x, f)
            print(f"  {f:9s} {a0:.4f} -> {a1:.4f}  ({a1 - a0:+.4f})")
        # descriptive: the 'early sign' on LONG trends, matched on how far the trend is from the flip
        L = x[(x["stance"] == "long")].dropna(subset=["leave10", "cont10", "lhead"]).copy()
        L["head_q"] = pd.qcut(L["lhead"].rank(method="first"), 3, labels=["near flip", "mid", "deep"])
        print("LONG trend, by distance from the flip: leave within 10 | mean cont10 (net)  — early=1 vs 0")
        for q, g in L.groupby("head_q"):
            e, n = g[g.early == 1], g[g.early == 0]
            print(f"  {q:9s} early n {len(e):5,} leave {e.leave10.mean():.3f} cont10 {e.cont10.mean() * 100:+.2f}%"
                  f" | others n {len(n):6,} leave {n.leave10.mean():.3f} cont10 {n.cont10.mean() * 100:+.2f}%")
        S = x[(x["stance"] == "short")].dropna(subset=["leave10", "cont10"])
        e, n = S[S.early == 1], S[S.early == 0]
        print(f"SHORT trend: early n {len(e):,} leave {e.leave10.mean():.3f} cont10 {e.cont10.mean() * 100:+.2f}% | "
              f"others n {len(n):,} leave {n.leave10.mean():.3f} cont10 {n.cont10.mean() * 100:+.2f}%")


if __name__ == "__main__":
    main()
