"""
EARLY SIGNS OF A TURN: while an index future's stance is LONG (or SHORT), does anything visible on the
Index Performance page say the label is about to change -- and to WHAT (FLAT, or the opposite side)?

Candidates, all known at the close of the day:
  press      the board's own pressure (walk-forward; the baseline every other sign must beat)
  breadth    members' own near-month stances: (LONG - SHORT) / members, signed by the index side
  breadth5   its change over 5 sessions (signed)
  tail_off   the last bucket (Rest 30 / Rest 9 ...) no longer on the index's side
  top_off    the first bucket (Top 10 / Top 2 ...) no longer on the index's side
  ew_off     the equal-weight 'All' basket no longer on the index's side (cap vs equal divergence)
  n_off      buckets (of 3) off the index's side
  next_off   index next-month stance differs from all-months

Outcomes per index-day with stance LONG or SHORT:
  chg10   label not the same 10 sessions later (the pressure target)
  any10   label changed at any point within 10 sessions
  opp10   the OPPOSITE side appeared within 10 sessions (LONG -> SHORT), not just FLAT
  fwd5 / fwd10  index future move over the next 5 / 10 sessions, signed by the stance

Tests (4 indices pooled + Nifty alone):
  A  walk-forward AUC: logit(pressure) alone vs logit(pressure) + sign, refit each January on earlier years
  B  stratified by pressure band: chg10 / opp10 / fwd10 with the sign on vs off, standard errors
     CLUSTERED BY STANCE RUN (days inside one run are one episode, not independent)
  C  lead time: index flips out of LONG/SHORT -- was the sign on in the 5 sessions before? vs how often it
     is on during runs that did NOT flip in the next 10 (false alarms)
  D  transitions: after LONG -> FLAT, how often SHORT next vs back to LONG

    python scripts/study_index_early_turn.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs

INDICES = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
SIGNS = ["breadth", "breadth5", "tail_off", "top_off", "ew_off", "n_off", "next_off"]


def auc(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cluster_ols(y, X, g):
    """OLS with cluster-robust SE. X includes the intercept. Returns (beta, se)."""
    y, X, g = np.asarray(y, float), np.asarray(X, float), np.asarray(g)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[ok], X[ok], g[ok]
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for k in np.unique(g):
        m = g == k
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(np.unique(g))
    c = G / max(G - 1, 1)
    V = c * XtX @ meat @ XtX
    return b, np.sqrt(np.diag(V)), G


def index_frame(panel: pd.DataFrame, sym: str) -> pd.DataFrame:
    a = panel[(panel["symbol"] == sym) & (panel["slot"] == "all")].sort_values("trade_date")
    a = a[["trade_date", "stance", "z", "ret1", "oi_dir"]].copy()
    a["stance"] = a["stance"].astype(object)
    nx = panel[(panel["symbol"] == sym) & (panel["slot"] == "next")][["trade_date", "stance"]]
    a = a.merge(nx.assign(next_st=nx["stance"].astype(object)).drop(columns="stance"), on="trade_date", how="left")
    a["symbol"], a["slot"] = sym, "all"
    pf = fs.pressure_frame(a)
    a["lhead"], a["slope"], a["oi_back"], a["surv"] = pf["lhead"].values, pf["slope"].values, \
        pf["oi_back"].values, pf["surv"].values
    return a.reset_index(drop=True)


def bucket_frame(panel: pd.DataFrame, sym: str, dates: pd.Series) -> pd.DataFrame:
    """Per date: each bucket's near stance and the members' breadth, using the basket in force that day."""
    ver = {}
    for d in pd.to_datetime(dates.unique()):
        m = xs.basket(d, sym)
        key = tuple((k, tuple(v)) for k, v in m["buckets"].items())
        ver.setdefault(key, []).append(d)
    out = []
    near = panel[panel["slot"] == "near"][["symbol", "trade_date", "stance"]]
    near = near.assign(symbol=near["symbol"].astype(object), stance=near["stance"].astype(object))
    for key, ds in ver.items():
        ds = pd.DatetimeIndex(sorted(ds))
        b = dict(key)
        names = list(b)
        cols = {}
        for i, (bn, mem) in enumerate(b.items()):
            s = xs.bucket_series(panel, mem, "near", bn).set_index("trade_date")["stance"]
            tag = "top" if i == 0 else "all" if bn.startswith("All") else "tail" if i == len(names) - 2 else f"b{i}"
            cols[tag] = s
        f = pd.DataFrame(cols).reindex(ds)
        allm = b[names[-1]]
        nm = near[near["symbol"].isin(allm) & near["trade_date"].isin(ds)]
        L = nm[nm["stance"] == "long"].groupby("trade_date").size()
        S = nm[nm["stance"] == "short"].groupby("trade_date").size()
        f["breadth_raw"] = (L.reindex(ds).fillna(0) - S.reindex(ds).fillna(0)) / len(allm)
        f["mid"] = cols.get("b1", pd.Series(dtype=object)).reindex(ds)
        out.append(f)
    return pd.concat(out).sort_index().rename_axis("trade_date").reset_index()


def build(panel: pd.DataFrame, sym: str) -> pd.DataFrame:
    a = index_frame(panel, sym)
    bf = bucket_frame(panel, sym, a["trade_date"])
    a = a.merge(bf, on="trade_date", how="left")
    d = a["stance"].map({"long": 1.0, "short": -1.0})
    a["d"] = d
    a["breadth"] = a["breadth_raw"] * d
    a["breadth5"] = (a["breadth_raw"] - a["breadth_raw"].shift(5)) * d
    for c, o in (("tail", "tail_off"), ("top", "top_off"), ("all", "ew_off")):
        a[o] = np.where(a[c].isin(["long", "short", "flat"]), (a[c] != a["stance"]).astype(float), np.nan)
    a["n_off"] = a[["top_off", "tail_off"]].sum(axis=1, min_count=2) + \
        np.where(a["mid"].isin(["long", "short", "flat"]), (a["mid"] != a["stance"]).astype(float), np.nan)
    a["next_off"] = np.where(a["next_st"].isin(["long", "short", "flat"]),
                             (a["next_st"] != a["stance"]).astype(float), np.nan)
    st = a["stance"].to_numpy()
    n = len(a)
    any10, opp10 = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if i + fs.PRESS_H >= n or st[i] not in ("long", "short"):
            continue
        w = st[i + 1:i + 1 + fs.PRESS_H]
        any10[i] = float((w != st[i]).any())
        opp10[i] = float((w == ("short" if st[i] == "long" else "long")).any())
    a["any10"], a["opp10"] = any10, opp10
    a["chg10"] = 1.0 - a["surv"]
    r = a["ret1"].astype(float).fillna(0.0)
    for h in (5, 10):
        f = r[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
        f[a.index >= n - h] = np.nan
        a[f"fwd{h}"] = f * d
    a["run"] = (a["stance"] != a["stance"].shift()).cumsum()
    a["sym"] = sym
    return a


def walk_pressure(panel: pd.DataFrame, a: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=a.index)
    for y in sorted(a["trade_date"].dt.year.unique()):
        model, _ = fs.pressure_model(panel, pd.Timestamp(y, 1, 1) - pd.Timedelta(days=1))
        if model is None:
            continue
        m = a["trade_date"].dt.year == y
        x = np.column_stack([np.ones(m.sum()), a.loc[m, ["lhead", "slope", "oi_back"]].to_numpy(float)])
        out[m] = 1 / (1 + np.exp(-np.clip(x @ model, -30, 30)))
    return out


def test_a(df: pd.DataFrame, label: str) -> None:
    """Walk-forward: does a sign add to pressure for chg10?"""
    print(f"\nA · walk-forward AUC for 'label changed 10 sessions later' — {label}")
    base = df.dropna(subset=["press", "chg10"])
    years = sorted(base["trade_date"].dt.year.unique())
    for s in ["press"] + SIGNS:
        ys, ps = [], []
        for y in years[1:]:
            tr = base[(base["trade_date"].dt.year < y)].dropna(subset=[s])
            te = base[(base["trade_date"].dt.year == y)].dropna(subset=[s])
            if len(tr) < 150 or len(te) < 20:
                continue
            Xtr = np.column_stack([logit(tr["press"])] + ([tr[s]] if s != "press" else []))
            Xte = np.column_stack([logit(te["press"])] + ([te[s]] if s != "press" else []))
            b = fs.logit_fit(Xtr, tr["chg10"].to_numpy())
            p = 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xte)), Xte]) @ b, -30, 30)))
            ys.append(te["chg10"].to_numpy())
            ps.append(p)
        if ys:
            yy, pp = np.concatenate(ys), np.concatenate(ps)
            print(f"  {s:9s} n {len(yy):5d}  AUC {auc(yy, pp):.3f}  (raw pressure AUC on same rows "
                  f"{auc(yy, -np.concatenate([base.loc[base['trade_date'].dt.year == y].dropna(subset=[s])['press'] for y in years[1:] if len(base[(base['trade_date'].dt.year < y)].dropna(subset=[s])) >= 150 and len(base[(base['trade_date'].dt.year == y)].dropna(subset=[s])) >= 20])):.3f})")


def test_b(df: pd.DataFrame, label: str) -> None:
    print(f"\nB · sign ON vs OFF, inside pressure bands, SE clustered by stance run — {label}")
    df = df.dropna(subset=["press"]).copy()
    df["band"] = pd.cut(df["press"], [0, .5, .65, .8, 1.01], labels=False)
    bd = pd.get_dummies(df["band"], prefix="b", drop_first=True).astype(float)
    g = df["sym"] + "_" + df["run"].astype(str)
    for s in SIGNS:
        x = df[s]
        if s in ("breadth", "breadth5"):
            on = (x < 0).astype(float)   # members leaning AGAINST the index / breadth falling against it
            on[x.isna()] = np.nan
        else:
            on = x if s != "n_off" else (x >= 2).astype(float).where(x.notna())
        line = f"  {s:9s} on {np.nanmean(on):5.1%} "
        for y in ("chg10", "opp10", "fwd5", "fwd10"):
            X = np.column_stack([np.ones(len(df)), on, bd.to_numpy()])
            b, se, G = cluster_ols(df[y], X, g)
            k = 100 if y.startswith("fwd") else 1
            line += f"| {y} {b[1] * k:+.3f}{'%' if k == 100 else ''} t {b[1] / se[1]:+.2f} "
        print(line + f"| runs {G}")


def test_c(df: pd.DataFrame, label: str) -> None:
    print(f"\nC · lead: sign on in the 5 sessions BEFORE the index left LONG/SHORT vs during runs that held — {label}")
    for s in ["tail_off", "top_off", "ew_off", "next_off", "breadth"]:
        hit, base_on = [], []
        for sym, a in df.groupby("sym"):
            a = a.reset_index(drop=True)
            on = (a[s] < 0) if s == "breadth" else (a[s] == 1)
            st = a["stance"].to_numpy()
            for i in range(6, len(a)):
                if st[i - 1] in ("long", "short") and st[i] != st[i - 1]:
                    hit.append(bool(on.iloc[i - 6:i - 1].any()))
            held = (a["any10"] == 0)
            base_on.append(on[held & a["stance"].isin(["long", "short"])])
        bo = pd.concat(base_on)
        print(f"  {s:9s} on before {np.mean(hit):5.1%} of {len(hit)} exits · on during held stretches "
              f"{bo.mean():5.1%} (any day)")


def test_d(df: pd.DataFrame) -> None:
    print("\nD · after a LONG/SHORT run ends, what comes next")
    rows = []
    for sym, a in df.groupby("sym"):
        runs = a.groupby("run").agg(st=("stance", "first")).reset_index()
        s = runs["st"].tolist()
        for i in range(len(s) - 2):
            if s[i] in ("long", "short") and s[i + 1] == "flat":
                rows.append((s[i], s[i + 2]))
            elif s[i] in ("long", "short") and s[i + 1] in ("long", "short"):
                rows.append((s[i], "direct " + s[i + 1]))
    t = pd.DataFrame(rows, columns=["from", "then"])
    print(t.groupby("from")["then"].value_counts(normalize=True).round(3).to_string())


def main() -> None:
    lat = fs.latest_session()
    panel = fs.get_panel(lat)
    frames = []
    for sym in INDICES:
        a = build(panel, sym)
        a["press"] = walk_pressure(panel, a)
        frames.append(a)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["stance"].isin(["long", "short"])]
    if sys.argv[1:] == ["--hold"]:
        return
    print(f"index-days in a LONG/SHORT stance: {len(df):,} · runs {df.groupby('sym')['run'].nunique().sum()}")
    print(df.groupby("sym")[["chg10", "opp10"]].mean().round(3).to_string())
    full = pd.concat(frames, ignore_index=True)
    test_a(df, "4 indices")
    test_a(df[df["sym"] == "NIFTY"], "Nifty")
    test_b(df, "4 indices")
    test_b(df[df["sym"] == "NIFTY"], "Nifty")
    test_c(full, "4 indices")
    test_d(full)
    out = Path(__file__).resolve().parents[1] / "data" / "futures_stance"
    df.to_parquet(out / "early_turn_frame.parquet")
    full.to_parquet(out / "early_turn_full.parquet")


if __name__ == "__main__":
    main()
