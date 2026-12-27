"""
Player stance study: does the label (a) last as long as the pressure column says, and
(b) say anything about where Nifty goes next? Run from the repo root:

    python scripts/study_player_stance.py

(a) walk-forward: refit each January on outcomes known before it. (b) Nifty from the NEXT open
(the file publishes after the close), non-overlapping by horizon, Newey-West t, halves shown.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analytics import player_stance as ps                       # noqa: E402
from src.analytics.big_players import PLAYER_ORDER, _load           # noqa: E402


def auc(y, p):
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def nw_t(y, x, lag):
    """t of the slope of y on x with Newey-West errors."""
    X = np.column_stack([np.ones(len(x)), x]); XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y; u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for l in range(1, lag + 1):
        g = u[l:].T @ u[:-l]; S += (1 - l / (lag + 1)) * (g + g.T)
    return b[1], b[1] / np.sqrt((XtX @ S @ XtX)[1, 1])


def main(as_of=date(2026, 12, 24)):
    wide, px, exp = _load(as_of)
    fr = ps.build(wide, exp)
    idx = fr["FII", "fut"].index
    print("sessions", len(idx), idx[0].date(), "->", idx[-1].date(), "incomplete files",
          int((~fr["FII", "fut"]["ok"]).sum()))
    print("\n== runs and base survival")
    for k, g in fr.items():
        s = g["stance"][g["stance"] != "no data"]
        runs = s.groupby((s != s.shift()).cumsum()).agg(["first", "size"])
        print(k, "days% up/flat/down", [round(100 * (s == x).mean()) for x in ("up", "flat", "down")],
              "median run", runs.groupby("first")["size"].median().to_dict(),
              "yearly |chg|", g["chg"].abs().groupby(g.index.year).median().round(1).to_dict())
    print("\n== (a) pressure, walk-forward")
    for book in ps.BOOKS:
        P = ps._pool(fr, book).dropna(subset=ps.F + ["surv", "side"])
        pos = pd.Series(np.arange(len(idx)), index=idx)
        rows = []
        for y in range(2020, 2027):
            cut = pos[idx >= pd.Timestamp(y, 1, 1)].iloc[0]
            tr = P[pos.reindex(P.index).to_numpy() + ps.PRESS_H < cut]
            te = P[P.index.year == y].copy()
            if len(tr) < ps.PRESS_MIN_FIT:
                continue
            b = ps.logit_fit(tr[ps.F].to_numpy(), tr["surv"].to_numpy())
            te["p"] = 1 / (1 + np.exp(-ps.SHRINK[book] * (np.column_stack([np.ones(len(te)), te[ps.F]]) @ b)))
            rows.append(te)
        T = pd.concat(rows)
        print(book, "rows", len(T), "base %.3f" % T.surv.mean(), "AUC %.3f" % auc(T.surv.to_numpy(), T.p),
              "by year", {y: round(auc(g.surv.to_numpy(), g.p), 2) for y, g in T.groupby(T.index.year)},
              "by player", {y: round(auc(g.surv.to_numpy(), g.p), 2) for y, g in T.groupby("player")})
        print(T.groupby(pd.cut(T.p, [0, .3, .4, .5, .6, .7, .8, 1]), observed=True).agg(
            n=("p", "size"), said=("p", "mean"), happened=("surv", "mean")).round(3).to_string())
    print("\n== (a2) the 5-session read still showing 2 sessions on, walk-forward")
    for book in ps.BOOKS:
        P = ps.short_pool(fr, book).dropna(subset=ps.SF + ["surv", "side"])
        pos, rows = pd.Series(np.arange(len(idx)), index=idx), []
        for y in range(2020, 2027):
            cut = pos[idx >= pd.Timestamp(y, 1, 1)].iloc[0]
            tr = P[pos.reindex(P.index).to_numpy() + ps.SHORT_H < cut]
            te = P[P.index.year == y].copy()
            if len(tr) < ps.PRESS_MIN_FIT:
                continue
            b = ps.logit_fit(tr[ps.SF].to_numpy(), tr["surv"].to_numpy())
            te["p"] = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(te)), te[ps.SF]]) @ b)))
            rows.append(te)
        T = pd.concat(rows)
        print(book, "rows", len(T), "base %.3f" % T.surv.mean(), "AUC %.3f" % auc(T.surv.to_numpy(), T.p),
              "by year", {y: round(float(auc(g.surv.to_numpy(), g.p)), 2) for y, g in T.groupby(T.index.year)})
        print(T.groupby(pd.cut(T.p, [0, .3, .4, .5, .6, .7, .8, .9, 1]), observed=True).agg(
            n=("p", "size"), said=("p", "mean"), happened=("surv", "mean")).round(3).to_string())
    print("\n== (b) direction: mean Nifty % after up minus after down")
    cl, op = px["close_val"], px["open_val"]
    res = []
    for col in ("stance", "recent"):
        for k, g in fr.items():
            sgn = g[col].map({"up": 1.0, "down": -1.0, "flat": 0.0})
            for h in (1, 2, 5, 10):
                y = ((cl.shift(-h) / op.shift(-1) - 1) * 100).reindex(idx)
                m = sgn.notna() & y.notna()
                b, t = nw_t(y[m].to_numpy(), sgn[m].to_numpy(), h)
                n = m.sum() // 2; ym, sm = y[m].to_numpy(), sgn[m].to_numpy()
                a = sm != 0
                res.append((col, *k, h, b, t, nw_t(ym[:n], sm[:n], h)[1], nw_t(ym[n:], sm[n:], h)[1],
                            100 * (np.sign(ym[a]) == sm[a]).mean()))
    R = pd.DataFrame(res, columns=["read", "player", "book", "h", "slope%", "t", "t_h1", "t_h2", "hit%"])
    print(len(R), "tests; largest |t|:"); print(R.reindex(R.t.abs().sort_values(ascending=False).index).head(10).round(2).to_string())
    print("FII:"); print(R[R.player == "FII"].round(2).to_string())
    past = (cl / cl.shift(ps.TREND_N) - 1).reindex(idx)
    print("same-time corr of 21-session change with Nifty's own 21-session move:",
          {k: round(g["chg"].rank().corr(past.rank()), 2) for k, g in fr.items()})
    print("\n== today")
    for k, g in fr.items():
        print(k, g.iloc[-1].drop("ok").to_dict(), "| last 12:", list(g["stance"].tail(12)), list(g["recent"].tail(6)))


if __name__ == "__main__":
    main()
