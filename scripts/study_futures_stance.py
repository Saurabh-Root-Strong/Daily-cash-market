"""Re-measure the Commodity Market stance table on NSE index and stock futures (2022-2026).

    python scripts/study_futures_stance.py [panel.parquet]

Every constant quoted by src/analytics/futures_stance.py comes from this script's output.
Pre-registered (rule copied from the commodity board, nothing tuned here):
  1. trend book: sign of z(21-session move) beyond 0.25, pooled equal weight, 5/10/21-session
     holds, excess over the same exposure of being long, Newey-West t, costs on turnover
  2. pressure: chance the stance still stands 10 sessions on (headroom, z slope, OI backing),
     walk-forward refit each January: AUC, calibration, and forward return by quintile
  3. 'What OI says': forward return by word; price leg vs OI leg in one regression
  4. 'What changed today': turnover / 5-day turnover / OI-day / volatility flags -> next move SIZE
     and direction, episode-counted
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.analytics import futures_stance as fs  # noqa: E402

COST = {"FUTIDX": 4.0, "FUTSTK": 10.0}     # round trip, bps (STT on the sell leg + charges + spread)


def nw_t(x, lags):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def fwd(p, h):
    out = pd.Series(np.nan, index=p.index)
    for _, g in p.groupby("symbol", sort=False):
        lr = np.log1p(g["ret1"].fillna(0.0))
        ok = g["ret1"].notna().astype(float)
        s = lr[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
        c = ok[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
        out.loc[g.index] = np.expm1(s).where(c >= h - 2)
    return out


def book(p, h, label):
    w = p["stance"].map({"long": 1.0, "short": -1.0}).fillna(0.0)
    r = p[f"f{h}"]
    # each symbol's own position change against the sleeve it replaces (h sessions ago)
    tw = (w - w.groupby(p["symbol"]).shift(h)).abs().fillna(w.abs())
    d = pd.DataFrame({"d": p["trade_date"], "w": w, "r": r, "c": p["inst"].map(COST), "tw": tw}).dropna()
    ret = (d.w * d.r).groupby(d.d).mean()
    expo = d.w.groupby(d.d).mean()
    bh = d.r.groupby(d.d).mean()
    tc = (d.c / 1e4 * 0.5 * d.tw).groupby(d.d).mean()
    net = ret - tc
    exc = net - expo.mean() * bh
    ann = 252 / h
    print(f"  {label:<10} h={h:<3} n={len(net):4d} net {net.mean()*ann*100:+6.2f}%/yr t {nw_t(net, h+5):+5.2f}"
          f" | excess {exc.mean()*ann*100:+6.2f}%/yr t {nw_t(exc, h+5):+5.2f} | expo {expo.mean():+.2f}"
          f" | hit {(exc > 0).mean():.0%}")
    return exc


def main(path=None):
    p = pd.read_parquet(path) if path else fs.build_panel("2026-12-11")
    for c in p.select_dtypes("category").columns:          # a cached (compacted) panel
        p[c] = p[c].astype(object)
    a = p[p["slot"] == "all"].sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    for h in (1, 5, 10, 21):
        a[f"f{h}"] = fwd(a, h)
    lab = a[a["stance"] != "no data"]
    print(f"rows {len(a):,}  stance-readable {len(lab):,}  symbols {a.symbol.nunique()}  "
          f"{lab.trade_date.min():%Y-%m-%d}..{lab.trade_date.max():%Y-%m-%d}")
    print(lab["stance"].value_counts(normalize=True).round(3).to_dict())

    print("\n1. TREND BOOK (excess over the same exposure of being long)")
    res = {}
    for nm, m in (("pooled", lab), ("index", lab[lab.inst == "FUTIDX"]), ("stocks", lab[lab.inst == "FUTSTK"])):
        for h in (5, 10, 21):
            res[(nm, h)] = book(m, h, nm)
    print("  by year, stocks, h=21:")
    e = res[("stocks", 21)]
    for y, v in e.groupby(e.index.year):
        print(f"    {y}: {v.mean()*12*100:+6.2f}%/yr t {nw_t(v, 26):+5.2f} n={len(v)}")
    print("  by year, index, h=21:")
    e = res[("index", 21)]
    for y, v in e.groupby(e.index.year):
        print(f"    {y}: {v.mean()*12*100:+6.2f}%/yr t {nw_t(v, 26):+5.2f} n={len(v)}")
    # per index
    for s in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        m = lab[lab.symbol == s]
        if len(m) > 200:
            book(m, 21, s[:10])

    # streaks
    runs = []
    for _, g in lab.groupby("symbol"):
        s = g["stance"]
        k = (s != s.shift()).cumsum()
        runs.append(s.groupby(k).agg(["first", "size"]))
    runs = pd.concat(runs)
    print("\n  median run:", runs.groupby("first")["size"].median().to_dict(),
          " changes/yr per symbol:", round(len(runs) / lab.groupby("symbol").size().sum() * 252, 1))

    print("\n2. PRESSURE (stance still standing 10 sessions on)")
    pf = fs.pressure_frame(a)
    pf = pf.merge(a[["symbol", "trade_date", "f5", "f10", "f21", "inst"]], on=["symbol", "trade_date"])
    F = ["lhead", "slope", "oi_back"]
    live = pf[pf.stance.isin(["long", "short"]) & pf[F].notna().all(axis=1)]
    print(f"  rows {len(live):,}  base survival {live.surv.mean():.3f}")
    scored = []
    for y in sorted(live.trade_date.dt.year.unique()):
        tr = live[(live.trade_date < pd.Timestamp(f"{y}-01-01")) & live.surv.notna()]
        te = live[(live.trade_date.dt.year == y) & live.surv.notna()]
        # an outcome 10 sessions on must be known before the test year starts
        tr = tr[tr.trade_date < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=16)]
        if len(tr) < fs.PRESS_MIN_FIT or te.empty:
            continue
        b = fs.logit_fit(tr[F].values, tr.surv.values)
        for cols, nm in ((F, "full"), (["lhead"], "head")):
            bb = fs.logit_fit(tr[cols].values, tr.surv.values)
            X = np.column_stack([np.ones(len(te)), te[cols].values])
            te = te.assign(**{f"p_{nm}": 1 / (1 + np.exp(-X @ bb))})
        print(f"    {y}: train {len(tr):,} test {len(te):,} AUC {auc(te.surv, te.p_full):.3f} "
              f"(headroom alone {auc(te.surv, te.p_head):.3f})  coef {np.round(b, 3)}")
        scored.append(te)
    sc = pd.concat(scored)
    print(f"  walk-forward AUC {auc(sc.surv, sc.p_full):.3f}  headroom-only {auc(sc.surv, sc.p_head):.3f}"
          f"  n {len(sc):,}  base {sc.surv.mean():.3f}")
    print("  by group:", {k: round(auc(v.surv, v.p_full), 3) for k, v in sc.groupby("inst")})
    q = pd.qcut(sc.p_full, 5, labels=False)
    d = sc.stance.map({"long": 1, "short": -1})
    tab = pd.DataFrame({"pred": sc.p_full.groupby(q).mean(), "actual": sc.surv.groupby(q).mean(),
                        "edge": sc.p_full.groupby(q).min()})
    for h in (5, 10, 21):
        tab[f"fwd{h}%yr"] = (d * sc[f"f{h}"]).groupby(q).mean() * 252 / h * 100
    # remaining life
    print(tab.round(3).to_string())
    print("  Brier", round(((sc.p_full - sc.surv) ** 2).mean(), 4), "vs base",
          round(((sc.surv.mean() - sc.surv) ** 2).mean(), 4))

    print("\n3. WHAT OI SAYS (all months, against the usual at this point of the cycle)")
    for h in (5, 21):
        print(f"  h={h}:", (a.groupby("oi_label")[f"f{h}"].mean() * 252 / h * 100).round(1).to_dict())
    for h in (5, 10, 21):
        m = a[["mom_w", "oi_ex", f"f{h}", "trade_date"]].dropna()
        m = m[np.isfinite(m.oi_ex)]
        X = np.column_stack([np.ones(len(m)), np.sign(m.mom_w), np.sign(m.oi_ex),
                             np.sign(m.mom_w) * np.sign(m.oi_ex)])
        y = m[f"f{h}"].values
        # daily cross-section means of each leg's contribution -> NW t on the time series
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        ts = []
        for j in (1, 2, 3):
            s = pd.Series(X[:, j] * (y - y.mean()), index=m.trade_date).groupby(level=0).mean()
            ts.append(nw_t(s.values, h + 5))
        print(f"  h={h}: coef price {coef[1]*1e4:+.1f}bp t {ts[0]:+.2f} | OI {coef[2]*1e4:+.1f}bp t {ts[1]:+.2f}"
              f" | interaction t {ts[2]:+.2f}")

    print("\n4. WHAT CHANGED TODAY -> next move SIZE (episode-counted) and direction")
    for h in (5, 10):
        a[f"abs{h}"] = a[f"f{h}"].abs()
        a[f"base{h}"] = a.groupby("symbol")[f"abs{h}"].transform(
            lambda s: s.shift(h + 1).rolling(252, min_periods=120).median())
    a["vol_ratio"] = a["vol21"] / a["vol63"]
    flags = {"turnover today >=2sd": a.turn_z >= 2, "turnover 5d >=2sd": a.turn5_z >= 2,
             "OI day top 5%": a.d_rank >= 0.95, "OI day top 5% (not expiry)": (a.d_rank >= 0.95) & (a.left > 0),
             "vol expanding 1.3x": a.vol_ratio >= 1.3}
    for nm, f in flags.items():
        f = f.fillna(False)
        for h in (5, 10):
            m = a[f & a[f"base{h}"].notna() & a[f"abs{h}"].notna()]
            o = a[~f & a[f"base{h}"].notna() & a[f"abs{h}"].notna()]
            ep = (f != f.groupby(a.symbol).shift().fillna(False)) & f
            e = a[ep & a[f"base{h}"].notna() & a[f"abs{h}"].notna()]
            ratio_e = (e[f"abs{h}"] / e[f"base{h}"])
            ratio_o = (o[f"abs{h}"] / o[f"base{h}"])
            sdiff = pd.Series((np.log(ratio_e).values), index=e.trade_date).groupby(level=0).mean() \
                - np.log(ratio_o).groupby(o.trade_date).mean().reindex(e.trade_date.unique()).values
            dirn = pd.Series(np.sign(e["mom"]).values * e[f"f{h}"].values, index=e.trade_date).groupby(level=0).mean()
            print(f"  {nm:<28} h={h:<2} fires {f.mean():5.1%} episodes {len(e):6,} size x{ratio_e.median():.2f} "
                  f"vs x{ratio_o.median():.2f} t {nw_t(sdiff.dropna().values, h+5):+5.2f} | "
                  f"with-trend dir t {nw_t(dirn.values, h+5):+5.2f}")


def auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    r = pd.Series(s).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
