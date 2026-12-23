"""
Sector Performance's 'next 1-2 days' read from the CASH file (cash_lean: the page's own rule on 5 sessions).

Fixed before running (23 Dec 2026). Sectors, subsectors (3+ stocks), single stocks that vote (Rs 1 Cr/day+).
  A  direction: return over the next 1 / 2 / 5 sessions against the same day's comparison (sector: the average sector;
     subsector: its own sector; stock: its sector), per date LONG minus SHORT. Counts at |t| >= 3 with both halves
     |t| >= 2 of the same sign. 2- and 5-session windows: every 2nd / 5th date. Also split by the row's Trend
     stance, and by 5-session turnover above / below its usual (does heavy trading behind the move matter?).
  B  the percentage: refit each January on earlier readings, AUC and said -> held by level. Sector rows use the
     sector fit; subsectors and stocks the subsector fit (as Trend stance's pressure does).

RESULT (11 seconds): in cash_lean above STUDY. Three direction cells of 45 passed: sectors where Trend stance agrees, next session
+15bp t +3.9 (two thirds of it the overnight gap, +10bp; open to close +5bp t +1.5: not tradable); sectors on busy
turnover, 2 sessions, +20bp t +3.1 (barely, not at 1 or 5 sessions); stocks with their trend, 2 sessions, -15bp
t -4.6 (a reversal). All under a 20bp round trip or level with it.
B holds at every level (AUC .83).

    python scripts/study_cash_lean.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analytics import cash_lean as cl
from src.analytics import sector_stance as sst


def auc(p, y) -> float:
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def t(d) -> float:
    return float(d.mean() / d.std() * np.sqrt(len(d))) if len(d) > 5 else np.nan


def direction(name, f, r, bench, ok, trend, busy) -> None:
    side = f["side"].where(ok)
    for h in (1, 2, 5):
        fw = sum(r.shift(-k).fillna(0) for k in range(1, h + 1)).where(r.shift(-1).notna())
        fb = sum(bench.shift(-k).fillna(0) for k in range(1, h + 1))
        x = (fw - fb).iloc[:-h]
        for tag, m in (("all", None), ("with trend", trend == side), ("against trend", trend == -side),
                       ("busy", busy > 0), ("quiet trading", busy <= 0)):
            s = side.iloc[:-h] if m is None else side.where(m).iloc[:-h]
            d = (x.where(s == 1).mean(axis=1) - x.where(s == -1).mean(axis=1)).dropna().iloc[::h]
            a, b = d.iloc[:len(d) // 2], d.iloc[len(d) // 2:]
            hit = ""
            if m is None:
                w = fw.iloc[:-h].where(s.abs() == 1).to_numpy()
                g = np.isfinite(w) & (w != 0)
                hit = f"; price went its way {(np.sign(w[g]) == s.to_numpy()[g]).mean():.1%} of {g.sum():,}"
            print(f"A {name:6s} next {h} {tag:14s} LONG-SHORT {d.mean() * 1e4:+6.1f}bp t {t(d):+.2f} halves "
                  f"{t(a):+.2f} / {t(b):+.2f} ({len(d)} dates){hit}")


def duration(name, f, ok, fit_f, fit_ok) -> None:
    P, Y = [], []
    yrs = f["side"].index.year
    for y in range(2020, yrs.max() + 1):
        c = cl.model(fit_f, pd.Timestamp(f"{y - 1}-12-31"), fit_ok)
        k = yrs == y
        yy = f["held2"].where(ok).loc[k].to_numpy()
        p = cl.press(f["head"].loc[k].to_numpy(), f["keep"].loc[k].to_numpy(), c)
        g = np.isfinite(yy) & np.isfinite(p)
        P.append(p[g])
        Y.append(yy[g])
    p, y = np.concatenate(P), np.concatenate(Y)
    b = np.digitize(p, [.35, .5, .65, .8])
    print(f"B {name} AUC {auc(p, y):.3f}, {len(p):,} rows, base {y.mean():.2f}; said->held",
          [(round(p[b == i].mean(), 2), round(y[b == i].mean(), 2), int((b == i).sum())) for i in range(5) if (b == i).any()])


def main() -> None:
    d = sst._cache_dir()
    pf, sf_, bf = (sorted(d.glob(f"{x}_*.parquet"))[-1] for x in ("panel", "stocks", "subs"))
    col = ["sector", "trade_date", "ret1", "n", "stance", "turn5_z"]
    side = {"long": 1.0, "short": -1.0, "flat": 0.0}
    P = pd.read_parquet(pf, columns=col)
    wide = lambda a, c: a.pivot(index="trade_date", columns="sector", values=c)                        # noqa: E731
    P["st"] = P["stance"].astype(object).map(side).astype(float)
    r = wide(P, "ret1")
    f, ok = cl.frame(r), wide(P, "n") >= sst.MIN_NAMES
    print("sector sides", f["side"].stack().value_counts(normalize=True).round(3).to_dict(), "sessions", len(r))
    print("changes of label a year", round(float((f["side"] != f["side"].shift()).iloc[300:].mean().mean() * 250), 0))
    avg = pd.DataFrame(np.repeat(r.where(ok).mean(axis=1).to_numpy()[:, None], r.shape[1], 1), r.index, r.columns)
    direction("sector", f, r, avg, ok, wide(P, "st"), wide(P, "turn5_z"))
    duration("sector", f, ok, f, ok)

    B = pd.read_parquet(bf, columns=col)
    B["sector"] = B["sector"].astype(str)
    B["st"] = B["stance"].astype(object).map(side).astype(float)
    rb = wide(B, "ret1").astype("float64")
    fb, okb = cl.frame(rb), wide(B, "n") >= sst.SUB_MIN_FIT_NAMES
    own = r[[c.split(sst.SEP)[0] for c in rb.columns]].set_axis(rb.columns, axis=1)
    direction("sub", fb, rb, own, okb, wide(B, "st"), wide(B, "turn5_z"))
    duration("sub", fb, okb, fb, okb)
    duration("sub1-2", fb, ~okb, fb, okb)

    S = pd.read_parquet(sf_, columns=["symbol", "sector", "trade_date", "r", "vote", "turn", "w0"])
    S["symbol"] = S["symbol"].astype(str)
    sec = S.groupby("symbol")["sector"].last().astype(str)
    pv = lambda c: S.pivot(index="trade_date", columns="symbol", values=c)                              # noqa: E731
    rs, vote = pv("r").astype("float32"), pv("vote").eq(True)
    busy = np.log((pv("turn") / pv("w0")).where(lambda v: v > 0)).rolling(5, min_periods=3).mean().astype("float32")
    del S
    fs_ = cl.frame(rs)
    m21 = rs.rolling(21, min_periods=15).sum()
    zz = (m21 - m21.rolling(252, min_periods=126).mean()) / m21.rolling(252, min_periods=126).std()
    st = np.sign(zz).where(zz.abs() >= sst.DEAD, 0.0)
    direction("stock", fs_, rs, r[sec.reindex(rs.columns)].set_axis(rs.columns, axis=1), vote, st, busy)
    duration("stock", fs_, vote, fb, okb)


if __name__ == "__main__":
    main()
