"""Re-measure the Commodity Market stance table on the 24 canonical NSE sectors (2018-2026).

    venv\\Scripts\\python.exe scripts/study_sector_stance.py

Every constant quoted by src/analytics/sector_stance.py comes from this script's output.
Pre-registered (rule copied from the commodity board, nothing tuned here):
  0. construction: the built sector series against NSE's own sector indices (daily return
     correlation, stance agreement), and how much of each year's turnover the taxonomy covers
  1. trend book: sign of z(21-session move) beyond 0.25, pooled equal weight over sectors,
     5/10/21-session holds, excess over the same exposure of being long, Newey-West t, by year
  2. against the market: does a 'leading' sector keep leading? Leading minus lagging, forward
     relative return, cross-section per day; and LONG sectors minus SHORT sectors
  3. pressure: chance the stance still stands 10 sessions on (headroom, z slope, breadth backing),
     walk-forward refit each January: AUC with and without breadth, calibration by the page's
     words, median sessions left, forward return by quintile (duration, or size?)
  4. 'What changed today': each flag -> next week's move SIZE vs the sector's own normal, and
     direction, episode-counted
Thin baskets (under MIN_NAMES voting stocks) are out of every test.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.analytics import sector_stance as ss  # noqa: E402
from src.data.repository import query_dataframe  # noqa: E402

COST_BP = 20.0          # round trip on a sector basket (STT both legs + charges + spread), bps

NSE_INDEX = {"Banking": "Nifty Bank", "IT": "Nifty IT", "Automobile": "Nifty Auto", "FMCG": "Nifty FMCG",
             "Pharma & Healthcare": "Nifty Pharma", "Metals & Mining": "Nifty Metal", "Realty": "Nifty Realty",
             "Media & Entertainment": "Nifty Media", "Oil & Gas": "Nifty Oil & Gas",
             "Consumer Durables": "Nifty Consumer Durables", "Defence": "Nifty India Defence",
             "Financial Services": "Nifty Financial Services Ex-Bank", "Power & Utilities": "Nifty Power",
             "Cement & Building Materials": "Nifty Cement", "Chemicals": "Nifty Chemicals",
             "Capital Goods": "Nifty Capital Goods", "Consumer Services": "Nifty Consumer Services",
             "Infrastructure": "Nifty Infrastructure"}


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


def auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    r = pd.Series(s).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def fwd(a, col, h, compound=True):
    """Move over the h sessions AFTER each row, same sector."""
    out = pd.Series(np.nan, index=a.index)
    for _, g in a.groupby("sector", sort=False):
        x = g[col].fillna(0.0)
        x = np.log1p(x) if compound else x
        s = x[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
        out.loc[g.index] = np.expm1(s) if compound else s
    return out


def _taught(live, y):
    """Rows whose outcome was known by 1 January of `y`, from the last PRESS_YEARS years, as the page's own fit."""
    t = pd.Timestamp(f"{y}-01-01")
    return (live.trade_date < t - pd.Timedelta(days=16)) & (live.trade_date > t - pd.DateOffset(years=ss.PRESS_YEARS))


def section0(a):
    print("0. CONSTRUCTION")
    cov = query_dataframe("""SELECT EXTRACT(year FROM d.trade_date) yr,
               SUM(CASE WHEN v.sector IS NOT NULL AND v.sector NOT IN ('ETF','Others') THEN turnover_lacs END)
               / SUM(turnover_lacs) mapped
               FROM daily_data d LEFT JOIN v_sector_master v USING(symbol) WHERE d.series = 'EQ' GROUP BY 1 ORDER BY 1""")
    print("  turnover covered by the taxonomy (today's names only):",
          {int(y): round(m, 2) for y, m in zip(cov.yr, cov.mapped)})
    names = list(NSE_INDEX.values())
    ix = query_dataframe(f"""SELECT index_name, trade_date, close_val FROM index_data
                             WHERE index_name IN ({', '.join('?' * len(names))})""", names)
    ix["trade_date"] = pd.to_datetime(ix["trade_date"]).astype("datetime64[ns]")
    ix = ix.drop_duplicates(["index_name", "trade_date"], keep="last").sort_values(["index_name", "trade_date"])
    rows = []
    for sec, nm in NSE_INDEX.items():
        s = a[a.sector == sec].set_index("trade_date")
        x = ix[ix.index_name == nm].set_index("trade_date")["close_val"]
        x = x.reindex(s.index)
        if x.notna().sum() < 150:
            continue
        r = x / x.shift() - 1
        both = pd.concat([s["ret1"], r], axis=1, keys=["mine", "nse"]).dropna()
        both = both[both.nse.abs() < 0.2]
        # the same stance rule on NSE's index
        z = None
        if x.notna().sum() > 300:
            mom = r.rolling(21, min_periods=15).sum()
            z = (mom - mom.rolling(252, min_periods=126).mean()) / mom.rolling(252, min_periods=126).std()
            lab = pd.Series(np.where(z.isna(), "no data", np.where(z.abs() < ss.DEAD, "flat",
                                                                   np.where(z > 0, "long", "short"))), index=z.index)
            m = (lab != "no data") & (s["stance"] != "no data")
            agree = (lab[m] == s["stance"][m]).mean()
            opp = (((lab[m] == "long") & (s["stance"][m] == "short")) | ((lab[m] == "short") & (s["stance"][m] == "long"))).mean()
        rows.append({"sector": sec, "index": nm, "days": len(both), "corr": round(both.corr().iloc[0, 1], 3),
                     "same_label": round(agree, 3) if z is not None else np.nan,
                     "opposite": round(opp, 3) if z is not None else np.nan})
    print(pd.DataFrame(rows).to_string(index=False))


def book(a, h, label):
    w = a["stance"].map({"long": 1.0, "short": -1.0}).fillna(0.0)
    r = a[f"f{h}"]
    tw = (w - w.groupby(a["sector"]).shift(h)).abs().fillna(w.abs())
    d = pd.DataFrame({"d": a["trade_date"], "w": w, "r": r, "tw": tw}).dropna()
    ret = (d.w * d.r).groupby(d.d).mean()
    expo = d.w.groupby(d.d).mean()
    bh = d.r.groupby(d.d).mean()
    tc = (COST_BP / 1e4 * 0.5 * d.tw).groupby(d.d).mean()
    net = ret - tc
    exc = net - expo.mean() * bh
    ann = 252 / h
    print(f"  {label:<10} h={h:<3} n={len(net):4d} net {net.mean()*ann*100:+6.2f}%/yr t {nw_t(net, h+5):+5.2f}"
          f" | excess {exc.mean()*ann*100:+6.2f}%/yr t {nw_t(exc, h+5):+5.2f} | expo {expo.mean():+.2f}"
          f" | gross {ret.mean()*ann*100:+6.2f}%/yr")
    return exc


def spread(a, col, plus, minus, fcol, h, label):
    """Per day: mean forward of `plus` rows minus mean of `minus` rows (cross-section)."""
    p = a[a[col] == plus].groupby("trade_date")[fcol].mean()
    m = a[a[col] == minus].groupby("trade_date")[fcol].mean()
    d = (p - m).dropna()
    print(f"  {label:<34} h={h:<3} days {len(d):4d}  {d.mean()*100:+.3f}%/{h}s  t {nw_t(d, h+5):+5.2f}  "
          f"({d.mean()*252/h*100:+.1f}%/yr)")
    return d


def main():
    p, s, _sp = ss.get_panel()
    if '--subs' in sys.argv:
        return section6(_sp)
    if '--stocks' in sys.argv:
        return section7(p, s, _sp)
    a = p.copy()
    for c in a.select_dtypes("category").columns:
        a[c] = a[c].astype(object)
    a = a.sort_values(["sector", "trade_date"]).reset_index(drop=True)
    for h in (1, 5, 10, 21):
        a[f"f{h}"] = fwd(a, "ret1", h)
        a[f"rf{h}"] = fwd(a, "rel1", h, compound=False)
    section0(a)
    lab = a[(a.stance != "no data") & (a.n >= ss.MIN_NAMES)]
    print(f"\nrows {len(a):,}  readable {len(lab):,}  sectors {lab.sector.nunique()}  "
          f"{lab.trade_date.min():%Y-%m-%d}..{lab.trade_date.max():%Y-%m-%d}")
    print("  label shares:", lab["stance"].value_counts(normalize=True).round(3).to_dict())

    print("\n1. TREND BOOK (each sector long/short its stance; excess over the same exposure of being long)")
    res = {h: book(lab, h, "pooled") for h in (5, 10, 21)}
    print("  by year, h=21:")
    for y, v in res[21].groupby(res[21].index.year):
        print(f"    {y}: {v.mean()*12*100:+6.2f}%/yr t {nw_t(v, 26):+5.2f} n={len(v)}")
    print("  long-only side (stance LONG vs all sectors same day), h=10:")
    spread(lab.assign(_a="all"), "stance", "long", "short", "f10", 10, "LONG sectors minus SHORT sectors")
    runs = []
    for _, g in lab.groupby("sector"):
        st = g["stance"]
        k = (st != st.shift()).cumsum()
        runs.append(st.groupby(k).agg(["first", "size"]))
    runs = pd.concat(runs)
    print("  median run:", runs.groupby("first")["size"].median().to_dict(),
          " changes/yr per sector:", round(len(runs) / len(lab) * 252, 1))

    print("\n2. AGAINST THE MARKET (relative stance on sector minus Nifty 500)")
    rl = lab[lab.rstance != "no data"]
    print("  label shares:", rl["rstance"].value_counts(normalize=True).round(3).to_dict())
    for h in (5, 10, 21):
        d = spread(rl, "rstance", "long", "short", f"rf{h}", h, "leading minus lagging (relative)")
        if h == 21:
            for y, v in d.groupby(d.index.year):
                print(f"      {y}: {v.mean()*100:+.3f}%/21s t {nw_t(v, 26):+5.2f}")
    for h in (10, 21):
        spread(lab, "stance", "long", "short", f"rf{h}", h, "LONG minus SHORT (relative fwd)")
    rr = []
    for _, g in rl.groupby("sector"):
        st = g["rstance"]
        k = (st != st.shift()).cumsum()
        rr.append(st.groupby(k).agg(["first", "size"]))
    rr = pd.concat(rr)
    print("  relative median run:", rr.groupby("first")["size"].median().to_dict())

    print("\n3. PRESSURE (stance still standing 10 sessions on)")
    pf = ss.pressure_frame(a)
    pf = pf.join(a[["n", "f5", "f10", "f21", "sector"]].rename(columns={"sector": "_s"}))
    # sessions the stance actually had left (censored at the end of the record -> NaN)
    left = pd.Series(np.nan, index=a.index)
    for _, g in a.groupby("sector", sort=False):
        st = g["stance"].to_numpy()
        n = len(st)
        out = np.full(n, np.nan)
        j = n - 1
        nxt = None
        for i in range(n - 1, -1, -1):
            if i < n - 1 and st[i] != st[i + 1]:
                nxt = i + 1
            out[i] = (nxt - i) if nxt is not None else np.nan
        left.loc[g.index] = out
    pf["left"] = left
    F = ss.FEATURES
    live = pf[pf.stance.isin(["long", "short"]) & pf[F + ["bback"]].notna().all(axis=1) & (pf.n >= ss.MIN_NAMES)]
    print(f"  rows {len(live):,}  base survival {live.surv.mean():.3f}")
    sets = {"full": F, "with_breadth": F + ["bback"], "head": ["lhead"]}
    scored = []
    for y in sorted(live.trade_date.dt.year.unique()):
        tr = live[_taught(live, y) & live.surv.notna()]
        te = live[(live.trade_date.dt.year == y) & live.surv.notna()].copy()
        if len(tr) < ss.PRESS_MIN_FIT or te.empty:
            continue
        for nm, cols in sets.items():
            bb = ss.logit_fit(tr[cols].values, tr.surv.values)
            X = np.column_stack([np.ones(len(te)), te[cols].values])
            te[f"p_{nm}"] = 1 / (1 + np.exp(-X @ bb))
            if nm == "full":
                coef = np.round(bb, 3)
        print(f"    {y}: train {len(tr):,} test {len(te):,} AUC full {auc(te.surv, te.p_full):.3f} "
              f"with-breadth {auc(te.surv, te.p_with_breadth):.3f} head {auc(te.surv, te.p_head):.3f}  coef {coef}")
        scored.append(te)
    sc = pd.concat(scored)
    print(f"  walk-forward AUC full {auc(sc.surv, sc.p_full):.3f}  with-breadth {auc(sc.surv, sc.p_with_breadth):.3f}"
          f"  headroom-only {auc(sc.surv, sc.p_head):.3f}  n {len(sc):,}  base {sc.surv.mean():.3f}")
    # paired by day: does breadth add?
    dd = sc.groupby("trade_date").apply(lambda g: pd.Series({
        "ll_f": -np.mean(g.surv * np.log(g.p_full) + (1 - g.surv) * np.log(1 - g.p_full)),
        "ll_n": -np.mean(g.surv * np.log(g.p_with_breadth) + (1 - g.surv) * np.log(1 - g.p_with_breadth))}))
    diff = dd.ll_f - dd.ll_n
    print(f"  log-loss gain from adding breadth per day {diff.mean():+.5f} t {nw_t(diff, 15):+.2f}")
    print("  AUC by sector:", {k: round(auc(v.surv, v.p_full), 2) for k, v in sc.groupby("sector")})
    for col in ("p_full", "p_with_breadth"):
        print(f"  bands ({col}): predicted / realised / median sessions left / rows")
        edges = [0.0] + [e for e, _ in ss.PRESS_WORDS] + [1.01]
        words = [ss.PRESS_FLOOR] + [w for _, w in ss.PRESS_WORDS]
        b = pd.cut(sc[col], edges, labels=words, right=False)
        for w in words:
            m = sc[b == w]
            if len(m):
                print(f"    {w:<14} {m[col].mean():.2f} / {m.surv.mean():.2f} / {m.left.median():.0f} / {len(m)}")
    for a0, b0 in ((2020, 2023), (2024, 2026)):
        x = sc[sc.trade_date.dt.year.between(a0, b0)]
        print(f"  {a0}-{b0}: said {x.p_full.mean():.2f} held {x.surv.mean():.2f}")
    q = pd.qcut(sc.p_full, 5, labels=False)
    d = sc.stance.map({"long": 1, "short": -1})
    tab = pd.DataFrame({"pred": sc.p_full.groupby(q).mean(), "actual": sc.surv.groupby(q).mean(),
                        "left_med": sc.left.groupby(q).median()})
    for h in (5, 10, 21):
        tab[f"fwd{h}%yr"] = (d * sc[f"f{h}"]).groupby(q).mean() * 252 / h * 100
    print(tab.round(3).to_string())
    print("  Brier", round(((sc.p_full - sc.surv) ** 2).mean(), 4), "vs base",
          round(((sc.surv.mean() - sc.surv) ** 2).mean(), 4))

    print("\n4. WHAT CHANGED TODAY -> next move SIZE (episode-counted) and direction")
    b = lab.copy()
    for h in (5, 10):
        b[f"abs{h}"] = b[f"f{h}"].abs()
        b[f"base{h}"] = b.groupby("sector")[f"abs{h}"].transform(
            lambda x: x.shift(h + 1).rolling(252, min_periods=120).median())
    flags = {"turnover today >=2sd": b.turn_z >= 2, "turnover 5d >=2sd": b.turn5_z >= 2,
             "vol expanding 1.3x": b.vol_ratio >= 1.3, "broad rally (adv top 5%)": b.adv_rank >= 0.95,
             "broad fall (adv bottom 5%)": b.adv_rank <= 0.05, "52w high": b.hi52, "52w low": b.lo52,
             "delivery high >=2sd": b.deliv_z >= 2, "delivery low <=-2sd": b.deliv_z <= -2,
             "stance flipped today": b.flip}
    for nm, f in flags.items():
        f = f.fillna(False).astype(bool)
        for h in (5, 10):
            ok = b[f"base{h}"].notna() & b[f"abs{h}"].notna()
            o = b[~f & ok]
            ep = f & ~f.groupby(b.sector).shift().fillna(False).astype(bool)
            e = b[ep & ok]
            if len(e) < 20:
                print(f"  {nm:<28} h={h:<2} episodes {len(e)} -- too few")
                continue
            ratio_e = e[f"abs{h}"] / e[f"base{h}"]
            ratio_o = o[f"abs{h}"] / o[f"base{h}"]
            lo = np.log(ratio_o.clip(lower=1e-4)).groupby(o.trade_date).mean()
            sdiff = pd.Series(np.log(ratio_e.clip(lower=1e-4)).values, index=e.trade_date).groupby(level=0).mean() \
                - lo.reindex(e.trade_date.unique()).values
            # direction: forward relative return of the flagged sector (vs market), and raw
            dr = pd.Series(e[f"rf{h}"].values, index=e.trade_date).groupby(level=0).mean()
            print(f"  {nm:<28} h={h:<2} fires {f.mean():5.1%} episodes {len(e):5,} size x{ratio_e.median():.2f} "
                  f"vs x{ratio_o.median():.2f} t {nw_t(sdiff.dropna().values, h+5):+5.2f} | rel fwd "
                  f"{dr.mean()*100:+.2f}% t {nw_t(dr.values, h+5):+5.2f}")
    section5(b)



def section5(a):
    """The one directional survivor, against the same day's OTHER sectors (not the market)."""
    print("\n5. 52-WEEK HIGH -> forward relative return vs the same day's other sectors")
    rng = np.random.default_rng(7)

    def ep_of(f):
        f = f.fillna(False).astype(bool)
        return f & ~f.groupby(a.sector).shift().fillna(False).astype(bool)

    def daily(f, h):
        e = a[ep_of(f) & a[f"rf{h}"].notna()]
        xs = a.groupby("trade_date")[f"rf{h}"].transform("mean")
        return pd.Series((e[f"rf{h}"] - xs[e.index]).values, index=e.trade_date).groupby(level=0).mean(), len(e)

    for h in (5, 10, 21):
        d, ne = daily(a.hi52, h)
        print(f"  h={h:<3} episodes {ne:5d} days {len(d):4d} {d.mean()*100:+.2f}% t {nw_t(d.values, h+5):+.2f} "
              f"net of {COST_BP:.0f}bp {(d.mean()-COST_BP/1e4)*100:+.2f}%")
        if h == 10:
            print("    by year:", {y: f"{v.mean()*100:+.2f} ({nw_t(v.values, h+5):+.1f})" for y, v in d.groupby(d.index.year)})
            real = d.mean()
    for nm, f in (("already leading", a.hi52 & (a.rstance == "long")),
                  ("leading, not at a high", (a.rstance == "long") & ~a.hi52)):
        d, ne = daily(f, 10)
        print(f"  {nm:<24} h=10 episodes {ne:5d} {d.mean()*100:+.2f}% t {nw_t(d.values, 15):+.2f}")
    pl = []
    for _ in range(200):
        sh = a.groupby("sector")["hi52"].transform(
            lambda x: pd.Series(np.roll(x.values, rng.integers(60, len(x) - 60)), index=x.index))
        pl.append(daily(sh.astype(bool), 10)[0].mean())
    pl = np.array(pl)
    nse_highs()
    print(f"  placebo (200 circular shifts within sector): mean {pl.mean()*100:+.3f}% max {pl.max()*100:+.3f}% "
          f"real {real*100:+.3f}% share >= real {np.mean(pl >= real):.3f}")


def nse_highs(h=10):
    """The same flag on NSE's own sector indices since 2013: no map of ours, no survivors' list."""
    names = ["Nifty Auto", "Nifty Bank", "Nifty FMCG", "Nifty IT", "Nifty Media", "Nifty Metal", "Nifty Pharma",
             "Nifty Realty", "Nifty Energy", "Nifty Infrastructure", "Nifty Financial Services", "Nifty PSU Bank",
             "Nifty Private Bank", "Nifty Commodities", "Nifty Consumer Durables", "Nifty Oil & Gas"]
    x = query_dataframe(f"""SELECT index_name, trade_date, close_val FROM index_data WHERE trade_date >= '2013-01-01'
                            AND index_name IN ({', '.join('?' * len(names))})""", names)
    c = x.drop_duplicates(["index_name", "trade_date"]).pivot(index="trade_date", columns="index_name", values="close_val")
    hi = c > c.shift().rolling(252, min_periods=200).max()
    f = c.shift(-h) / c - 1
    d = (f.where(hi).mean(axis=1) - f.where(~hi & c.notna()).mean(axis=1)).dropna()
    print(f"  NSE's own {c.shape[1]} sector indices, 52w high minus the others, h={h}: {d.mean()*100:+.2f}% t {nw_t(d, h+5):+.2f} days {len(d)}")


def section6(sp):
    """Subsectors (segment, else NSE basic industry): pressure walk-forward fitted on 3+ stock
    baskets, scored separately on 3+ and on 1-2 stock baskets; 'vs sector' persistence; 52-week
    high against the same sector's other subsectors."""
    print("\n6. SUBSECTORS")
    a = sp.copy()
    for c in a.select_dtypes("category").columns:
        a[c] = a[c].astype(object)
    for c in a.select_dtypes("float32").columns:
        a[c] = a[c].astype("float64")
    a = a.sort_values(["sector", "trade_date"]).reset_index(drop=True)
    for h in (5, 10):
        a[f"rf{h}"] = fwd(a, "rel1", h, compound=False)
    a["nm"] = a.groupby("sector")["n"].transform(lambda x: x.rolling(21, min_periods=1).median())
    pf = ss.pressure_frame(a).join(a[["nm"]])
    F = ss.FEATURES
    live = pf[pf.stance.isin(["long", "short"]) & pf[F].notna().all(axis=1) & pf.surv.notna() & (pf.nm >= 1)]
    print(f"  readable long/short rows {len(live):,}; groups {a.sector.nunique()}")
    sc = []
    for y in range(2020, 2027):
        tr = live[_taught(live, y) & (live.nm >= ss.SUB_MIN_FIT_NAMES)]
        te = live[live.trade_date.dt.year == y].copy()
        b = ss.logit_fit(tr[F].values, tr.surv.values)
        te["p"] = 1 / (1 + np.exp(-np.column_stack([np.ones(len(te)), te[F].values]) @ b))
        sc.append(te)
    sc = pd.concat(sc)
    edges = [0.0] + [e for e, _ in ss.PRESS_WORDS] + [1.01]
    words = [ss.PRESS_FLOOR] + [w for _, w in ss.PRESS_WORDS]
    for nm, m in (("3+ stocks", sc.nm >= 3), ("1-2 stocks", sc.nm < 3), ("single stock", sc.nm < 1.5)):
        x = sc[m]
        print(f"  {nm:<13} AUC {auc(x.surv, x.p):.3f} n {len(x):,} base {x.surv.mean():.3f}")
        b = pd.cut(x.p, edges, labels=words, right=False)
        print("    " + " · ".join(f"{w} {x.p[b == w].mean():.2f}->{x.surv[b == w].mean():.2f}" for w in words if (b == w).any()))
    lab = a[(a.nm >= 3) & (a.rstance != "no data")]
    for h in (5, 10):
        xs = lab.groupby(["parent", "trade_date"])[f"rf{h}"].transform("mean")
        d = (lab[f"rf{h}"] - xs)
        dl = d[lab.rstance == "long"].groupby(lab.trade_date[lab.rstance == "long"]).mean()
        ds = d[lab.rstance == "short"].groupby(lab.trade_date[lab.rstance == "short"]).mean()
        sp_ = (dl - ds).dropna()
        print(f"  leading minus lagging its sector (3+ stocks) h={h}: {sp_.mean()*100:+.3f}% t {nw_t(sp_, h+5):+.2f}")
    for nmin in (3, 1):
        b = a[a.nm >= nmin]
        f = b.hi52.fillna(False).astype(bool)
        ep = f & ~f.groupby(b.sector).shift().fillna(False).astype(bool)
        xs = b.groupby(["parent", "trade_date"])["rf10"].transform("mean")
        e = b[ep & b.rf10.notna()]
        d = (e.rf10 - xs[e.index]).groupby(e.trade_date).mean()
        print(f"  52w high vs same-sector subsectors ({nmin}+ stocks) h=10: episodes {len(e)} {d.mean()*100:+.2f}% "
              f"t {nw_t(d, 15):+.2f}; by year " + str({y: round(v.mean()*100, 2) for y, v in d.groupby(d.index.year)}))


def _sub_models(sp):
    """Walk-forward subsector pressure fits, one per year (as the board refits), keyed by year."""
    a = sp.copy()
    for c in a.select_dtypes("category").columns:
        a[c] = a[c].astype(object)
    for c in a.select_dtypes("float32").columns:
        a[c] = a[c].astype("float64")
    a = a.sort_values(["sector", "trade_date"]).reset_index(drop=True)
    a["nm"] = a.groupby("sector")["n"].transform(lambda x: x.rolling(21, min_periods=1).median())
    pf = ss.pressure_frame(a).join(a[["nm"]])
    F = ss.FEATURES
    live = pf[pf.stance.isin(["long", "short"]) & pf[F].notna().all(axis=1) & pf.surv.notna()
              & (pf.nm >= ss.SUB_MIN_FIT_NAMES)]
    return {y: ss.logit_fit(*(lambda tr: (tr[F].values, tr.surv.values))(
        live[_taught(live, y)])) for y in range(2020, 2027)}


def section7(p, s, sp):
    """Stocks inside their subsector: the same stance rule on one stock, 'vs peers' = the other
    stocks of its subsector (itself left out). Pressure scored with the SUBSECTOR model (what the
    page uses) and with a stock-fitted one, walk-forward; own trend, vs-peers and 52-week high
    against the same subsector's other stocks, liquid stocks only (w0 >= LIQ_MIN on the day)."""
    print("\n7. STOCKS INSIDE THEIR SUBSECTOR")
    parts = []
    for sec in sorted(s["sector"].astype(str).unique()):
        k = ss.build_stock_panel(s, p, sector=sec)
        if len(k):
            parts.append(k)
    a = pd.concat(parts, ignore_index=True)
    for c in a.select_dtypes("category").columns:
        a[c] = a[c].astype(object)
    a = a.sort_values(["sector", "trade_date"]).reset_index(drop=True)
    print(f"  stocks {a.sector.nunique():,}, stock-sessions {len(a):,}")
    for h in (5, 10, 21):
        a[f"rf{h}"] = fwd(a, "rel1", h, compound=False)
    F = ss.FEATURES
    pf = ss.pressure_frame(a).join(a[["liquid"]])
    live = pf[pf.stance.isin(["long", "short"]) & pf[F].notna().all(axis=1) & pf.surv.notna()]
    mods = _sub_models(sp)
    sc = []
    for y in range(2020, 2027):
        te = live[live.trade_date.dt.year == y].copy()
        X = np.column_stack([np.ones(len(te)), te[F].values])
        te["p_sub"] = 1 / (1 + np.exp(-X @ mods[y]))
        tr = live[(live.trade_date < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=16)) & live.liquid.astype(bool)]
        tr = tr.sample(min(len(tr), 400000), random_state=0)
        te["p_stk"] = 1 / (1 + np.exp(-X @ ss.logit_fit(tr[F].values, tr.surv.values)))
        sc.append(te)
    sc = pd.concat(sc)
    edges = [0.0] + [e for e, _ in ss.PRESS_WORDS] + [1.01]
    words = [ss.PRESS_FLOOR] + [w for _, w in ss.PRESS_WORDS]
    for nm, m in (("liquid", sc.liquid.astype(bool)), ("illiquid", ~sc.liquid.astype(bool))):
        x = sc[m]
        print(f"  pressure {nm:<9} AUC subsector-model {auc(x.surv, x.p_sub):.3f} · stock-fitted "
              f"{auc(x.surv, x.p_stk):.3f}  n {len(x):,} base {x.surv.mean():.3f}")
        for col in ("p_sub", "p_stk"):
            b = pd.cut(x[col], edges, labels=words, right=False)
            print(f"    {col}: " + " · ".join(f"{w} {x[col][b == w].mean():.2f}->{x.surv[b == w].mean():.2f} "
                                             f"({(b == w).mean():.0%})" for w in words if (b == w).any()))
    L = a[a.liquid.astype(bool)]
    for lab, col in (("own trend LONG minus SHORT", "stance"), ("leading minus lagging peers", "rstance")):
        for h in (5, 10, 21):
            x = L[L[col].isin(["long", "short"]) & L[f"rf{h}"].notna()]
            g = x.groupby(["trade_date", col])[f"rf{h}"].mean().unstack()
            d = (g["long"] - g["short"]).dropna()
            yrs = {yy: round(v.mean() * 100, 2) for yy, v in d.groupby(d.index.year)} if h == 10 else ""
            print(f"  {lab:<30} h={h:<3} {d.mean()*100:+.3f}% t {nw_t(d, h+5):+.2f} {yrs}")
    f = L.hi52.fillna(False).astype(bool)
    prev = a.groupby("sector")["hi52"].shift().reindex(L.index).fillna(False).astype(bool)
    e = L[f & ~prev & L.rf10.notna()]
    for h in (5, 10, 21):
        d = e[f"rf{h}"].groupby(e.trade_date).mean().dropna()
        print(f"  52w high vs its subsector peers h={h}: episodes {len(e)} {d.mean()*100:+.2f}% t {nw_t(d, h+5):+.2f}"
              + (" by year " + str({yy: round(v.mean()*100, 2) for yy, v in d.groupby(d.index.year)}) if h == 10 else ""))
    f = L.lo52.fillna(False).astype(bool)
    prev = a.groupby("sector")["lo52"].shift().reindex(L.index).fillna(False).astype(bool)
    e = L[f & ~prev & L.rf10.notna()]
    d = e["rf10"].groupby(e.trade_date).mean().dropna()
    print(f"  52w low  vs its subsector peers h=10: episodes {len(e)} {d.mean()*100:+.2f}% t {nw_t(d, 15):+.2f}")


if __name__ == "__main__":
    main()
