"""'next 1-2 days' row: how long the 5-session word has stood, and is it fading? (pre-registered 21 Dec 2026)

The row reads the last 5 sessions (price x open interest, all months together). User question: when it
says '▼ down', how many sessions has it said so, are positions being CLOSED (long unwinding) or OPENED
(short build-up), and is the read weakening (can turn) or still strong?

Pre-registered before looking at outcomes:
  rows      all-months rows with a side (q5 in long/short build-up, short covering, long unwinding)
  features  mag    |r5| / (vol21 * sqrt 5)        how big the 5-session move is for this book
            drop   (ret[t-4] + ret[t-3]) * side / |r5|   share of the move in the 2 sessions that leave
                   the window in the next 2 sessions (KNOWN today: window arithmetic)
            run    log(1 + sessions the same side has stood)
            close  1 if unwinding / covering (positions closed), 0 if build-up (opened)
            oimag  |oi5|                           size of the OI change vs its usual path
            today  ret[t] * side > 0               the latest session still went the word's way
  outcome A same side 2 sessions later (q5 side unchanged)  -> logistic, walk-forward by year,
            AUC vs mag alone; kept if it adds >= 0.02 AUC and calibrates
  outcome B next 2 sessions' move signed by side -> OLS, month-clustered; bar |t| >= 3, halves >= 2
  books     index futures and stock futures separately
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

F = ["mag", "drop", "run", "close", "oimag", "today"]
OUT = ROOT / "data/futures_stance/lean_strength_frame.parquet"


def frame() -> pd.DataFrame:
    p = pd.read_parquet(sorted(glob.glob(str(ROOT / "data/futures_stance/panel_*.parquet")))[-1])
    lf = fs.lean_frame(p)
    v = p[p["slot"] == "all"][["symbol", "trade_date", "vol21"]]
    lf = lf.merge(v, on=["symbol", "trade_date"], how="left").sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    g = lf.groupby("symbol", sort=False)
    lf["side"] = lf["q5"].map(fs.LEAN_SIDE).fillna(0).astype(int)
    r = lf["ret1"].astype(float)
    lf["mag"] = lf["r5"].abs() / (lf["vol21"] * np.sqrt(fs.LEAN_N))
    old = g["ret1"].shift(fs.LEAN_N - 1).astype(float) + g["ret1"].shift(fs.LEAN_N - 2).astype(float)
    lf["drop"] = (old * lf["side"] / lf["r5"].abs()).clip(-3, 3)
    # run of the same side (consecutive sessions, any side change or a gap restarts it)
    brk = (lf["side"] != g["side"].shift()) | (lf["trade_date"] - g["trade_date"].shift()).dt.days.gt(fs.LEAN_GAP_DAYS)
    lf["runn"] = lf.groupby((brk | lf["symbol"].ne(lf["symbol"].shift())).cumsum()).cumcount() + 1
    lf["run"] = np.log1p(lf["runn"])
    lf["close"] = lf["q5"].isin(["long unwinding", "short covering"]).astype(float)
    lf["oimag"] = lf["oi5"].abs()
    lf["today"] = (r * lf["side"] > 0).astype(float)
    s2 = g["side"].shift(-fs.LEAN_H)
    ahead = (g["trade_date"].shift(-fs.LEAN_H) - lf["trade_date"]).dt.days
    lf["held2"] = np.where(s2.isna() | (ahead > fs.LEAN_GAP_DAYS) | g["q5"].shift(-fs.LEAN_H).eq("—"), np.nan,
                           (s2 == lf["side"]).astype(float))
    f1, f2 = g["ret1"].shift(-1).astype(float), g["ret1"].shift(-2).astype(float)
    lf["fwd2"] = np.where(ahead > fs.LEAN_GAP_DAYS, np.nan, (f1 + f2) * lf["side"] * 100)
    lf["mkt2"] = lf.groupby(["inst", "trade_date"])["fwd2"].transform("mean")   # sign-mixed; used for stocks only
    lf["month"] = lf["trade_date"].dt.to_period("M").astype(str)
    lf["year"] = lf["trade_date"].dt.year
    d = lf[(lf["side"] != 0)].dropna(subset=F)
    d.to_parquet(OUT)
    return d


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def ols_cl(y, X, groups):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1],) * 2)
    for gg in np.unique(groups):
        m = groups == gg
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = XtXi @ meat @ XtXi * G / max(G - 1, 1)
    return b, b / np.sqrt(np.diag(V))


def zs(X, mu, sd):
    return (X - mu) / sd


def walk(d: pd.DataFrame, cols: list) -> tuple:
    """Walk-forward by year: fit on years before, score the year. Returns (auc, frame of preds)."""
    out = []
    for y in sorted(d["year"].unique())[1:]:
        tr, te = d[d["year"] < y].dropna(subset=["held2"]), d[d["year"] == y].dropna(subset=["held2"])
        if len(tr) < 500 or te.empty:
            continue
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        b = fs.logit_fit(zs(tr[cols], mu, sd).values, tr["held2"].values)
        x = np.column_stack([np.ones(len(te)), zs(te[cols], mu, sd).values])
        out.append(te.assign(pr=1 / (1 + np.exp(-x @ b))))
    o = pd.concat(out)
    return auc(o["held2"], o["pr"]), o


def report(d: pd.DataFrame) -> None:
    for inst in ("FUTIDX", "FUTSTK"):
        x = d[d["inst"] == inst]
        h = x.dropna(subset=["held2"])
        print(f"\n=== {inst}: {len(x):,} sided rows, held 2 sessions later {h.held2.mean():.1%} ===")
        print("held2 by run length:", h.groupby(h["runn"].clip(upper=8))["held2"].mean().round(3).to_dict())
        print("held2 by drop-off tercile:", h.groupby(pd.qcut(h["drop"], 3, labels=["low", "mid", "high"]),
                                                       observed=True)["held2"].mean().round(3).to_dict())
        print("held2 closing vs opening:", h.groupby("close")["held2"].mean().round(3).to_dict())
        print("held2 today with/against:", h.groupby("today")["held2"].mean().round(3).to_dict())
        a0, _ = walk(x, ["mag"])
        a1, o = walk(x, F)
        print(f"walk-forward AUC: mag alone {a0:.3f} · all features {a1:.3f} (gain {a1 - a0:+.3f})")
        for c in F:
            ac, _ = walk(x, [c])
            print(f"   {c:6s} alone AUC {ac:.3f}")
        o["band"] = pd.cut(o["pr"], [0, .35, .5, .65, 1], labels=["<35", "35-50", "50-65", ">65"])
        print("calibration (pred band -> held):", o.groupby("band", observed=True).agg(
            pred=("pr", "mean"), held=("held2", "mean"), n=("held2", "size")).round(3).to_dict("index"))
        # outcome B: price continuation
        y = x.dropna(subset=["fwd2"]).copy()
        mid = y["trade_date"].median()
        print("next 2 sessions with the word's side (%, mean):", round(y.fwd2.mean(), 3),
              "| hit", f"{(y.fwd2 > 0).mean():.1%}")
        for c in F:
            res = []
            for part in (y, y[y.trade_date <= mid], y[y.trade_date > mid]):
                X = zs(part[[c]], part[c].mean(), part[c].std() or 1).values
                _, tt = ols_cl(part["fwd2"].values, X, part["month"].values)
                res.append(tt[1])
            ok = abs(res[0]) >= 3 and np.sign(res[1]) == np.sign(res[2]) == np.sign(res[0]) and min(map(abs, res[1:])) >= 2
            print(f"   fwd2 ~ {c:6s} t {res[0]:+5.2f}  H1 {res[1]:+5.2f}  H2 {res[2]:+5.2f}  {'PASS' if ok else 'no'}")


if __name__ == "__main__":
    report(frame())
