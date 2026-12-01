"""The numbers quoted on the Futures Analysis page (1 Dec 2026): does who-did-what, the calendar
carry or the composite stock score say anything about the next session or the next week?

    venv\\Scripts\\python scripts/study_futures_board.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
import numpy as np
import pandas as pd

import src.analytics.fno_signals as fs
from src.data.repository import query_dataframe as Q

F = Q("SELECT trade_date, symbol, expiry_date, close_price, contracts, open_interest FROM fno_bhavcopy "
      "WHERE instrument = 'FUTIDX' AND symbol IN ('NIFTY', 'BANKNIFTY')")
X = Q("SELECT trade_date, index_name, close_val FROM index_data WHERE index_name IN ('Nifty 50', 'Nifty Bank')")
for d in (F, X):
    d["trade_date"] = pd.to_datetime(d["trade_date"]).astype("datetime64[ns]")
F["expiry_date"] = pd.to_datetime(F["expiry_date"]).astype("datetime64[ns]")
F = F[F.expiry_date >= F.trade_date].sort_values(["symbol", "expiry_date", "trade_date"])
ses = np.array(sorted(X[X.index_name == "Nifty 50"].trade_date.unique()))
ses = ses[ses >= pd.Timestamp("2022-01-01")]
pv = dict(zip(ses[1:], ses[:-1]))
pos = {d: i for i, d in enumerate(ses)}
g = F.groupby(["symbol", "expiry_date"])
F["p0"], F["o0"], F["v0"] = g.close_price.shift(), g.open_interest.shift(), g.contracts.shift()
F["ok"] = g.trade_date.shift() == F.trade_date.map(pv)


def agg(s):
    rows = []
    for d, x in F[F.symbol == s].groupby("trade_date"):
        live = x[x.expiry_date > d].sort_values("expiry_date")
        if d not in pos or live.empty:
            continue
        n, t, car = live.iloc[0], live[live.contracts > 0], np.nan
        o, p = live.open_interest.sum(), live.o0.where(live.ok, 0).fillna(0).sum()
        if len(t) >= 2:
            a, b = t.iloc[0], t.iloc[1]
            car = (b.close_price / a.close_price - 1) * 36500 / (b.expiry_date - a.expiry_date).days
        good = n.ok and n.v0 > 0 and n.contracts > 0
        rows.append((d, n.close_price / n.p0 - 1 if good else np.nan, o / p - 1 if p > 0 else np.nan, car,
                     (x.expiry_date == d).any()))
    return pd.DataFrame(rows, columns=["d", "r", "oi", "car", "exp"]).set_index("d")


def rk(a, b):
    z = pd.concat([a, b], axis=1).dropna()
    c = z.iloc[:, 0].rank().corr(z.iloc[:, 1].rank())
    return f"{c:+.3f} t {c * np.sqrt(len(z)):+.1f} n {len(z)}"


for s, n in (("NIFTY", "Nifty 50"), ("BANKNIFTY", "Nifty Bank")):
    a = agg(s)
    x = X[X.index_name == n].set_index("trade_date").close_val.sort_index()
    x = x[x.index.isin(ses)]
    a["nx"], a["n5"] = (x.shift(-1) / x - 1).reindex(a.index), (x.shift(-5) / x - 1).reindex(a.index)
    a["sr"] = (x / x.shift(1) - 1).reindex(a.index)
    quiet = a.exp | (a.oi.abs() < .005) | a.r.isna()
    a["st"] = np.where(quiet, "quiet", np.where(a.oi > 0, np.where(a.r > 0, "LB", "SB"), np.where(a.r > 0, "SC", "LU")))
    print("\n", s, len(a), "base up", round((a.nx > 0).mean(), 3), "base mean", round(a.nx.mean(), 5))
    for k, v in a.groupby("st").nx:
        e = v.dropna() - a.nx.mean()
        print("  ", k, len(e), f"next day {v.mean():+.4f} up {(v > 0).mean():.3f} t vs base {e.mean() / e.std() * np.sqrt(len(e)):+.1f}")
    print("  OI x direction -> next day", rk(np.sign(a.r) * a.oi.where(~a.exp), a.nx))
    print("  carry quantiles", a.car.quantile([.05, .25, .5, .75, .95]).round(1).tolist(), "share >=6.5", round((a.car >= 6.5).mean(), 2),
          "0-3", round(a.car.between(0, 3).mean(), 2), "<0", int((a.car < 0).sum()))
    print("  carry -> 1d", rk(a.car, a.nx), "| -> 5d non-overlapping", rk(a.car[::5], a.n5[::5]), "| change -> 1d", rk(a.car.diff(), a.nx))
    print("  negative carry: next", round(a.nx[a.car < 0].mean(), 4), "5d", round(a.n5[a.car < 0].mean(), 4), "base 5d", round(a.n5.mean(), 4))
    f, out = F[F.symbol == s], []
    for e, ge in f.groupby("expiry_date"):
        if ge.trade_date.max() != e or e not in pos:
            continue
        for k in range(8):
            z = f[f.trade_date == ses[pos[e] - k]] if pos[e] >= k else f.iloc[:0]
            t = z.open_interest.sum()
            if t:
                out.append((k, 1 - z[z.expiry_date == e].open_interest.sum() / t))
    print("  rolled share by sessions left (20/50/80%)")
    print(pd.DataFrame(out, columns=["left", "r"]).groupby("left").r.quantile([.2, .5, .8]).unstack().round(2).T.to_string())

C = Q("SELECT symbol, trade_date, close_price c FROM daily_data WHERE trade_date >= '2022-01-01' AND series = 'EQ'")
C["trade_date"] = pd.to_datetime(C["trade_date"]).astype("datetime64[ns]")
P = C.pivot_table(index="trade_date", columns="symbol", values="c").reindex(ses)
R1, R5, R0 = P.shift(-1) / P - 1, P.shift(-5) / P - 1, P / P.shift(1) - 1
R1, R5 = R1.where(R1.abs() < .2), R5.where(R5.abs() < .3)      # raw closes: drops splits
out = []
for d in ses[5:-6:5]:
    t = fs.get_fno_composite_signals(pd.Timestamp(d).date())
    if t.empty:
        continue
    t = t.set_index("symbol")
    r0, r1, r5 = (R.loc[d].reindex(t.index) for R in (R0, R1, R5))
    m = {"same day": t.composite_score.rank().corr(r0.rank())}
    for c in ("composite_score", "score_oi", "score_coc", "score_pcr", "score_roll", "score_mp"):
        m[c + " 1d"], m[c + " 5d"] = t[c].rank().corr(r1.rank()), t[c].rank().corr(r5.rank())
    for lb in ("STRONG BUY", "BUY", "SELL", "STRONG SELL"):
        k = t.signal_label == lb
        m["1d vs all " + lb], m["5d vs all " + lb], m["count " + lb] = r1[k].mean() - r1.mean(), r5[k].mean() - r5.mean(), k.sum()
    out.append(m)
o = pd.DataFrame(out)
print("\nstock score, dates", len(o))
print(pd.DataFrame({"mean": o.mean(), "t": o.mean() / o.std() * np.sqrt(o.count())}).round(4).to_string())

# ── the score against what can actually be traded: the same FUTURE, no ex-date in the window ──
# Raw cash closes flatter the basis factor twice: a coming dividend lowers the basis and then the
# price, and the cash close is a 15:00-15:30 average that catches up with the future next morning.
fu = Q("SELECT trade_date, symbol, expiry_date e, close_price c, open_price o, contracts v FROM fno_bhavcopy WHERE instrument = 'FUTSTK'")
ca = Q("SELECT symbol, ex_date FROM corp_actions WHERE ex_date >= DATE '2022-01-01'")
for k in ("trade_date", "e"):
    fu[k] = pd.to_datetime(fu[k]).astype("datetime64[ns]")
fu = fu[fu.v > 0]
ex = {}
for s, d in zip(ca.symbol, pd.to_datetime(ca.ex_date)):
    ex.setdefault(s, set()).add(d)
by = {d: x.set_index(["symbol", "e"]) for d, x in fu.groupby("trade_date")}
tab = []
for i in range(5, len(ses) - 6, 5):
    d, d1, d5 = ses[i], ses[i + 1], ses[i + 5]
    t = fs.get_fno_composite_signals(pd.Timestamp(d).date()).set_index("symbol")
    x0 = by[d].reset_index()
    x0 = x0[x0.e > d5].sort_values("e").drop_duplicates("symbol").set_index("symbol")       # one contract, alive all week
    at = lambda day, col: by[day][col].reindex(pd.MultiIndex.from_arrays([x0.index, x0.e])).set_axis(x0.index)
    r1, r5, ro = at(d1, "c") / x0.c - 1, at(d5, "c") / x0.c - 1, at(d1, "c") / at(d1, "o") - 1
    r1, r5, ro = r1.where(r1.abs() < .2), r5.where(r5.abs() < .3), ro.where(ro.abs() < .2)
    clean = [s for s in t.index if s in x0.index and not any(d < z <= ses[i + 15 if i + 15 < len(ses) else -1] for z in ex.get(s, ()))]
    u = t.loc[clean]
    m = {"n": len(u)}
    for c in ("composite_score", "score_coc", "score_pcr"):
        for lab, r in (("1d", r1), ("5d", r5), ("next open-close", ro)):
            m[f"{c} {lab}"] = u[c].rank().corr(r.reindex(u.index).rank())
    for lb in ("STRONG BUY", "BUY", "SELL", "STRONG SELL"):
        k = u.index[u.signal_label == lb]
        for lab, r in (("1d", r1), ("5d", r5), ("next open-close", ro)):
            m[f"{lab} vs all {lb}"] = r.reindex(k).mean() - r.reindex(u.index).mean()
    tab.append(m)
o = pd.DataFrame(tab)
print("\nthe same score on the future itself, no ex-date within 15 sessions, dates", len(o))
print(pd.DataFrame({"mean": o.mean(), "t": o.mean() / o.std() * np.sqrt(o.count()),
                    "t since Aug-2026 auction": o.tail(16).mean() / o.tail(16).std() * 4}).round(4).to_string())
