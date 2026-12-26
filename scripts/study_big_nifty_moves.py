"""
Big Nifty 50 moves: which sectors carry them, and does any sector's stance turn first?

600 / 1,000 points are read as 2.4% / 4% (what they are at 25,000): 600 points was 5.5% in 2018.
A swing = the closes from one turning point to the next, both at least that far apart (known only afterwards).

  A  during: each sector's own move, how often it beat Nifty, and its share of the Nifty points (today's members and
     weights, moved back by price; the rebuilt index is checked against the real one).
  B  before: Master stance on the turning day and 5 sessions earlier against its everyday rate, and which day it
     turned to the new side, against the day Nifty's own stance (same rule) did.
  C  as a warning, using only what was known that day: after a session with the sector SHORT (or lagging, or delivery
     SHORT), how often Nifty closed 4% lower within 20 sessions, against other days. Chance level: the same signals slid
     along the calendar, best of all sectors kept (many sectors are tried, one always looks good). Also by half.
  D  all sectors together: does a model with every sector's reading beat one with Nifty's own?

RESULT (26 Dec 2026, 2018-26, 32 rallies and 32 falls of 4%): Banking is the biggest carrier in 94 / 88 of 100, by weight
(a third of Nifty gives 36 / 39% of the points). Financial Services, Realty, Infrastructure, Metals move more than Nifty
both ways; FMCG and Pharma less. No sector turns first dependably: at the top Banking was SHORT 20 in 100, every day 38.
Of 24 sectors one stood out as a warning, IT SHORT (31 against 15 in 100, p under .01 for one search but 12 searches were
made); on the unseen 2014-17 it fails (15 against 19) and the first day of a SHORT spell says nothing (22 against 22).
All sectors together do worse than Nifty's own reading (AUC .45 against .56). Descriptive only.

    python scripts/study_big_nifty_moves.py
"""
from __future__ import annotations

import glob
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.analytics import delivery_stance as ds
from src.analytics.sector_stance import EXCLUDE, logit_fit
from src.data.repository import query_dataframe

warnings.filterwarnings("ignore")
BIG, H = .04, 20
OUT = ROOT / "data/big_nifty_moves/summary.json"


def swings(c: np.ndarray, pct: float) -> list:
    """[(start, end, +1 / -1)] of completed zigzag legs of at least `pct`, on closes."""
    out, lo, hi, d, last = [], 0, 0, 0, 0
    for i in range(1, len(c)):
        if d >= 0 and c[i] > c[hi]:
            hi = i
        if d <= 0 and c[i] < c[lo]:
            lo = i
        if d >= 0 and c[i] <= c[hi] * (1 - pct):
            if d == 1:
                out.append((last, hi, 1))
            last, d, lo = hi, -1, i
        elif d <= 0 and c[i] >= c[lo] * (1 + pct):
            if d == -1:
                out.append((last, lo, -1))
            last, d, hi = lo, 1, i
    return out


def auc(p, y) -> float:
    r, a = pd.Series(p).rank().to_numpy(), y == 1
    return float((r[a].sum() - a.sum() * (a.sum() + 1) / 2) / (a.sum() * (~a).sum()))


def main() -> None:
    p = pd.read_parquet(sorted(glob.glob(str(ROOT / "data/sector_stance/panel_v*.parquet")))[-1])
    p["sector"] = p["sector"].astype(str)
    p = p[~p["sector"].isin(EXCLUDE)]
    wide = lambda v: p.pivot(index="trade_date", columns="sector", values=v)                      # noqa: E731
    R = wide("ret1")
    days, S = R.index, list(R.columns)
    code = lambda v: wide(v).replace({"long": 1., "short": -1., "flat": 0., "no data": np.nan}).astype(float)  # noqa: E731
    st, rs = code("stance"), code("rstance")
    n = query_dataframe("SELECT trade_date d, close_val c FROM index_data WHERE index_name = 'Nifty 50' ORDER BY 1", [])
    n = n.assign(d=pd.to_datetime(n["d"]).astype("datetime64[ns]")).drop_duplicates("d").set_index("d")["c"].astype(float)
    print("sessions", len(days), "without a Nifty close:", [str(x.date()) for x in days[~days.isin(n.index)]][:8])
    n = n.reindex(days).ffill()
    c, nr = n.to_numpy(), n.pct_change()
    m = nr.rolling(21, min_periods=15).sum()
    nz = (m - m.rolling(252, min_periods=126).mean()) / m.rolling(252, min_periods=126).std()
    ns = np.sign(nz).where(nz.abs() >= .25, 0.).where(nz.notna())
    lvl = np.log1p(R.fillna(0)).cumsum().to_numpy()
    f = sorted(glob.glob(str(ROOT / "data/sector_stance/stocks_v*.parquet")))[-1]
    s = pd.read_parquet(f, columns=["symbol", "sector", "sub", "trade_date", "r", "turn", "deliv_per", "w", "w_sub", "w0"])
    _, syms, t = ds.tables(s, ("r", "turn", "deliv_per", "w"), days)
    sec = s.drop_duplicates("symbol", keep="last").assign(symbol=lambda z: z["symbol"].astype(str)).set_index("symbol")["sector"].astype(str)
    del s
    g = sec.reindex([str(x) for x in syms]).to_numpy()
    dl = ds.frame(ds.basket(ds.daily(t["r"], t["turn"], t["deliv_per"]), t["w"], g, days))["side"].reindex(columns=S)
    half = np.asarray(days < pd.Timestamp("2022-07-01"))

    # the Nifty rebuilt from today's members: weight on a past day = today's, moved back by price
    w0 = json.loads(Path(sorted(glob.glob(str(ROOT / "data/index_weights/weights_NIFTY_*.json")))[-1]).read_text(encoding="utf-8"))["w"]
    names = {str(x): i for i, x in enumerate(syms)}
    mem = [x for x in w0 if x in names]
    r = np.nan_to_num(t["r"][:, [names[x] for x in mem]].astype(float))
    back = np.exp(np.log1p(r).cumsum(0))
    val = np.array([w0[x] for x in mem]) * back / back[-1]
    msec = np.array([sec[x] for x in mem])
    wt = val / val.sum(1, keepdims=True)
    pts = np.vstack([np.zeros(len(mem)), wt[:-1] * r[1:]])                     # each stock's part of the day's move
    W = pd.Series(np.array([w0[x] for x in mem]), index=msec).groupby(level=0).sum()
    W = W / W.sum()
    reb = pd.Series(pts.sum(1), index=days)
    print(f"rebuilt Nifty against the real one, daily: corr {np.corrcoef(reb[1:], nr[1:])[0, 1]:.3f}; members read {len(mem)} of {len(w0)}")

    keep = {"from": f"{days[0]:%Y-%m-%d}", "to": f"{days[-1]:%Y-%m-%d}"}
    for pct in (.024, BIG):
        L = [x for x in swings(c, pct)]
        for d, tag in ((1, "RALLY"), (-1, "FALL")):
            k = [(a, b) for a, b, q in L if q == d]
            size = np.array([c[b] / c[a] - 1 for a, b in k])
            mv = np.array([np.exp(lvl[b] - lvl[a]) - 1 for a, b in k])
            con = np.array([[pts[a + 1:b + 1, msec == x].sum() for x in S] for a, b in k])
            share = con / con.sum(1, keepdims=True)
            early = np.array([days[a] < pd.Timestamp("2022-07-01") for a, b in k])
            top = np.argmax(con * d, 1)
            o = pd.DataFrame({"weight": [W.get(x, 0) for x in S], "share of points": np.median(share, 0),
                              "biggest carrier": [(top == i).mean() for i in range(len(S))],
                              "median move": np.median(mv, 0), "moved more than Nifty": ((mv - size[:, None]) * d > 0).mean(0),
                              "2018-22": ((mv - size[:, None]) * d > 0)[early].mean(0),
                              "2022-26": ((mv - size[:, None]) * d > 0)[~early].mean(0),
                              "went the same way": (mv * d > 0).mean(0)}, index=S)
            if pct == BIG:
                keep[tag] = {"n": len(k), "size": float(np.median(size)), "sectors": {
                    x: {"share": float(o.at[x, "share of points"]), "top": float(o.at[x, "biggest carrier"]),
                        "beat": float(o.at[x, "moved more than Nifty"]), "halves": [float(o.at[x, "2018-22"]), float(o.at[x, "2022-26"])],
                        "move": float(o.at[x, "median move"])} for x in S}}
            print(f"\nA {tag} of {pct:.1%}+ : {len(k)} swings, median {np.median(size):+.1%} in {np.median([b - a for a, b in k]):.0f} sessions, "
                  f"{early.sum()} before Jul 2022")
            print(o.sort_values("share of points" if pct == BIG else "moved more than Nifty", ascending=False).head(24 if pct == BIG else 8)
                  .map(lambda v: f"{v:.0%}").to_string())
        if pct != BIG:
            continue
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(keep, indent=1), encoding="utf-8")            # read by Sector Performance
        for d, tag in ((-1, "FALL"), (1, "RALLY")):
            k = [(a, b) for a, b, q in L if q == d and a > 200]
            a0 = np.array([a for a, b in k])

            def lead(sig):
                """Sessions from the turning day to the first day on the new side (from 10 sessions before it)."""
                out = []
                for a, b in k:
                    w = np.flatnonzero(sig[a - 10:b + 1] == d)
                    out.append(w[0] - 10 if len(w) else np.nan)
                return np.array(out, float)
            nl = lead(ns.to_numpy())
            rows = {}
            for x in S:
                v, l = st[x].to_numpy(), lead(st[x].to_numpy())
                q = np.isfinite(l) & np.isfinite(nl)
                rows[x] = {"every day": np.nanmean(v == d), "5 before": np.mean(v[a0 - 5] == d), "turning day": np.mean(v[a0] == d),
                           "5 after": np.mean(v[np.minimum(a0 + 5, len(v) - 1)] == d), "median day it turned": np.nanmedian(l),
                           "before Nifty": np.mean(l[q] < nl[q]), "after Nifty": np.mean(l[q] > nl[q])}
            o = pd.DataFrame(rows).T
            v = ns.to_numpy()
            print(f"\nB before a {tag} ({len(k)}): share of times the sector already showed {'SHORT' if d < 0 else 'LONG'}. Nifty itself: every day "
                  f"{np.nanmean(v == d):.0%}, 5 before {np.mean(v[a0 - 5] == d):.0%}, turning day {np.mean(v[a0] == d):.0%}, turned on day {np.nanmedian(nl):+.0f}")
            print(o.sort_values("turning day", ascending=False).round(2).to_string())

    # C
    fwd = np.full((len(c), 2), np.nan)
    for i in range(len(c) - H):
        w = c[i + 1:i + 1 + H] / c[i] - 1
        fwd[i] = w.min() <= -BIG, w.max() >= BIG
    ok = np.isfinite(fwd[:, 0]) & (np.arange(len(c)) > 200)
    rng = np.random.default_rng(0)
    slides = rng.integers(60, ok.sum() - 60, 400)
    near = (n / n.rolling(63, min_periods=40).max() > .98).to_numpy()
    print(f"\nC within {H} sessions Nifty closed 4% lower after {fwd[ok, 0].mean():.0%} of days, 4% higher after {fwd[ok, 1].mean():.0%}")
    for col, d, what in ((0, -1, "4% FALL"), (1, 1, "4% RISE")):
        y = fwd[ok, col]
        for tag, T in (("Master stance", st), ("against Nifty 500", rs), ("delivery stance", dl)):
            for cond, mask in (("any day", np.ones(ok.sum(), bool)), ("Nifty within 2% of its 3-month high", near[ok])):
                X = np.nan_to_num((T.to_numpy()[ok] == d).astype(float))

                def gap(yy):
                    a, b = X[mask], yy[mask][:, None]
                    na = a.sum(0)
                    return np.where((na > 60) & (len(a) - na > 60), (a * b).sum(0) / na - ((1 - a) * b).sum(0) / (len(a) - na), np.nan)
                g0 = gap(y)
                null = np.array([np.nanmax(gap(np.roll(y, z))) for z in slides])
                i = np.argsort(-np.nan_to_num(g0, nan=-9))[:3]
                hh = half[ok]
                sp = []
                for q in i:
                    x = X[:, q] == 1
                    sp.append(f"{S[q]} {y[mask & x].mean():.0%} vs {y[mask & ~x].mean():.0%} (halves {y[mask & x & hh].mean() - y[mask & ~x & hh].mean():+.0%} / "
                              f"{y[mask & x & ~hh].mean() - y[mask & ~x & ~hh].mean():+.0%}) p {np.mean(null >= g0[q]):.2f}")
                print(f"C {what} | {tag:17s} {'SHORT' if d < 0 else 'LONG'} | {cond}: " + "; ".join(sp))
        cnt = (st.to_numpy()[ok] == d).sum(1)
        hi = cnt >= 12
        nn = ns.to_numpy()[ok]
        print(f"C {what} | half or more of the sectors that way: {y[hi].mean():.0%} vs {y[~hi].mean():.0%}; while Nifty itself is not: "
              f"{y[hi & (nn != d)].mean():.0%} (n {(hi & (nn != d)).sum()})")

    # C2: Nifty's own weight standing on each side (today's members, weights moved back by price)
    sw = pd.DataFrame({x: wt[:, msec == x].sum(1) for x in sorted(set(msec)) if x in S}, index=days)
    for d, col, what in ((-1, 0, "4% FALL"), (1, 1, "4% RISE")):
        part = (sw * (st[sw.columns] == d)).sum(1).to_numpy()[ok]
        y, hh = fwd[ok, col], half[ok]
        for cut in (.5, .7):
            x = part >= cut
            g0 = y[x].mean() - y[~x].mean()
            null = [np.roll(y, z)[x].mean() - np.roll(y, z)[~x].mean() for z in slides]
            print(f"C {what} | {cut:.0%}+ of Nifty's weight {'SHORT' if d < 0 else 'LONG'} (n {x.sum()}): {y[x].mean():.0%} vs {y[~x].mean():.0%} "
                  f"(halves {y[x & hh].mean() - y[~x & hh].mean():+.0%} / {y[x & ~hh].mean() - y[~x & ~hh].mean():+.0%}) p {np.mean(np.array(null) >= g0):.2f}")

    # C3: the one sector that stood out, on years the search did not see (NSE's Nifty IT index, same rule)
    q = query_dataframe("SELECT trade_date d, index_name k, close_val c FROM index_data WHERE index_name IN ('Nifty 50', 'Nifty IT')", [])
    q = q.assign(d=pd.to_datetime(q["d"])).drop_duplicates(["d", "k"]).pivot(index="d", columns="k", values="c").astype(float).dropna()
    m = q["Nifty IT"].pct_change().rolling(21, min_periods=15).sum()
    z = (m - m.rolling(252, min_periods=126).mean()) / m.rolling(252, min_periods=126).std()
    low = q["Nifty 50"][::-1].rolling(H, min_periods=H).min()[::-1].shift(-1) / q["Nifty 50"] - 1
    k = z.notna() & low.notna()
    for a, b in (("2013", "2018"), ("2018", "2022-07"), ("2022-07", "2027")):
        w = k & (q.index >= a) & (q.index < b)
        print(f"C Nifty IT index SHORT, {a} to {b}: 4% fall within {H} sessions {(low[w & (z <= -.25)] <= -BIG).mean():.0%} vs "
              f"{(low[w & (z > -.25)] <= -BIG).mean():.0%} (n {(w & (z <= -.25)).sum()})")

    # D
    Z = wide("z").clip(-4, 4).to_numpy()
    vol = np.log(nr.rolling(21).std()).to_numpy()
    base = np.column_stack([nz.clip(-4, 4), vol])
    yr = days.year.to_numpy()
    for col, what in ((0, "4% FALL"), (1, "4% RISE")):
        res = {}
        for tag, F in (("Nifty's own reading + volatility", base), ("plus every sector's reading", np.column_stack([base, np.nan_to_num(Z)]))):
            P = np.full(len(c), np.nan)
            for q in range(2021, 2027):
                te = np.flatnonzero((yr == q) & ok)
                tr = np.flatnonzero(ok & (np.arange(len(c)) < np.flatnonzero(yr == q)[0] - H) & np.isfinite(F).all(1))
                mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
                b = logit_fit((F[tr] - mu) / sd, fwd[tr, col])
                P[te] = b[0] + ((F[te] - mu) / sd) @ b[1:]
            q = np.isfinite(P)
            res[tag] = auc(P[q], fwd[q, col])
        print(f"D {what}, 2021-26, each year from the years before, AUC (0.50 = coin): " + "; ".join(f"{k} {v:.2f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
