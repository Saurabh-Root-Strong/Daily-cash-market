"""Early signs a near + next futures trend is turning — and whether the PRICE turns with it.

python scripts/study_fno_turns_early.py

Universe: F&O stocks, Jan 2023 -> panel end. Trend side d = +1 (near + next both LONG) / -1 (both SHORT).
(a) Transitions: yesterday d, today still d / near≠next / FLAT / opposite -> next 1/2/5/10 sessions'
    all-months futures move minus the same day's average stock, signed by d (negative = price turned
    against the old trend), counted per market day; and the chance the label reaches the opposite side.
(b) Early signs WHILE the label still reads d (signed so + = warning): near z close to the line,
    near z falling over 5 sessions, far month against, all-months already off d, 5-session futures
    price x OI word against, near OI against, turnover spike, volatility expanding.
    Outcomes: label leaves d within 5 sessions; signed net move. Pre-registered bar: |t| >= 3 per day,
    both halves (2023-24, 2025-26) same sign with |t| >= 2.
(c) Walk-forward logistic (refit each January on earlier years): AUC for 'label leaves in 5' and for
    'price turns over 5 sessions' (signed net move < 0).
(d) Trading the label over the FULL daily series (never filter rows first): position at the close,
    next session's market-netted return, 0.10% per unit of position change. Rules: hold the joint
    label; flatten on a warning; reverse on a warning; 2-session confirmation (hysteresis).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analytics import fno_turns as ft          # noqa: E402
from src.analytics import futures_stance as fs     # noqa: E402

COST = 0.0010
SIDE = {"long": 1, "short": -1}


def tday(v: pd.Series, dates: pd.Series) -> tuple:
    d = v.groupby(dates).mean().dropna()
    if len(d) < 30 or d.std() == 0:
        return np.nan, np.nan, len(d)
    return d.mean() * 1e4, d.mean() / d.std() * np.sqrt(len(d)), len(d)


def auc(y, s) -> float:
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load():
    p = pd.read_parquet(glob.glob("data/futures_stance/panel_v6_*.parquet")[0])
    jf = ft.joint_frame(p)
    s = p[p["inst"] == "FUTSTK"]
    w = s.pivot_table(index=["symbol", "trade_date"], columns="slot",
                      values=["z", "oi_dir", "turn_z", "vol21", "vol63"], aggfunc="first", observed=True)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    jf = jf.merge(w.reset_index(), on=["symbol", "trade_date"], how="left")
    lf = fs.lean_frame(p)[["symbol", "trade_date", "q5"]]
    jf = jf.merge(lf, on=["symbol", "trade_date"], how="left")
    jf = jf.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    g = jf.groupby("symbol", sort=False)
    r = jf["ret1"].astype(float)
    ok1 = (g["trade_date"].shift(-1) - jf["trade_date"]).dt.days <= 7
    jf["r_next"] = g["ret1"].shift(-1).astype(float).where(ok1)
    jf["x_next"] = jf["r_next"] - jf.groupby("trade_date")["r_next"].transform("mean")
    lr = np.log1p(r.fillna(0.0))
    for k in (1, 2, 5, 10):
        f = sum(lr.groupby(jf["symbol"]).shift(-i) for i in range(1, k + 1))
        ok = (g["trade_date"].shift(-k) - jf["trade_date"]).dt.days <= k * 1.6 + 6
        f = np.expm1(f.where(ok))
        jf[f"x{k}"] = f - f.groupby(jf["trade_date"]).transform("mean")
    # sessions the current joint label still has left (0 = it changes tomorrow)
    new = jf["joint"] != g["joint"].shift()
    run = new.astype(int).groupby(jf["symbol"]).cumsum()
    size = jf.groupby([jf["symbol"], run])["joint"].transform("size")
    jf["rem"] = size - jf["run_n"]
    last = jf.groupby([jf["symbol"], run])["trade_date"].transform("max") == g["trade_date"].transform("max")
    jf.loc[last, "rem"] = np.nan                         # run still open at the panel's end: unknown
    jf["opp10"] = np.nan
    lab = jf["joint"].to_numpy()
    sym = jf["symbol"].to_numpy()
    opp = np.full(len(jf), np.nan)
    for i in range(len(jf)):
        d = SIDE.get(lab[i - 1]) if i and sym[i - 1] == sym[i] else None
        if d is None:
            continue
        hit = 0.0
        for j in range(i, min(i + 10, len(jf))):
            if sym[j] != sym[i]:
                hit = np.nan if j - i < 10 else hit
                break
            if SIDE.get(lab[j]) == -d:
                hit = 1.0
                break
        else:
            if i + 10 > len(jf):
                hit = np.nan
        opp[i] = hit
    jf["opp10"] = opp
    return jf[jf["trade_date"] >= "2023-01-01"].reset_index(drop=True)


def transitions(jf):
    g = jf.groupby("symbol", sort=False)
    prev = g["joint"].shift()
    d = prev.map(SIDE)
    e = jf[d.notna()].assign(d=d[d.notna()])
    e["state"] = np.select([e["joint"].map(SIDE) == e["d"], e["joint"] == "mixed", e["joint"] == "flat",
                            e["joint"].map(SIDE) == -e["d"]], ["still", "near≠next", "flat", "opposite"], "other")
    print("\n(a) yesterday LONG/SHORT -> today:  rows | signed net bp (t) 1 / 2 / 5 / 10 sessions | reach opposite in 10")
    for stt, h in e.groupby("state"):
        cells = []
        for k in (1, 2, 5, 10):
            bp, t, _ = tday(h[f"x{k}"] * h["d"], h["trade_date"])
            cells.append(f"{bp:+6.1f} ({t:+.1f})")
        print(f"   {stt:10s} {len(h):7d} | " + " / ".join(cells) + f" | {h['opp10'].mean():.0%}")
    for stt in ("near≠next", "flat"):
        h = e[e["state"] == stt]
        for lo, hi in (("2023", "2024-12-31"), ("2025", "2026-12-31")):
            hh = h[(h["trade_date"] >= lo) & (h["trade_date"] <= hi)]
            print(f"   halves {stt:10s} {lo}: 5s", tuple(round(v, 2) for v in tday(hh["x5"] * hh["d"], hh["trade_date"])[:2]))
    return e


def features(jf):
    d = jf["joint"].map(SIDE)
    x = jf[d.notna()].copy()
    x["d"] = d[d.notna()]
    zn = x["z_near"].astype(float)
    g = jf.groupby("symbol", sort=False)
    z5 = g["z_near"].shift(5).astype(float).reindex(x.index)
    F = pd.DataFrame(index=x.index)
    F["head_small"] = ((zn.abs() - fs.DEAD) < 0.25).astype(float)                 # within 0.25σ of the line
    F["z_falling"] = (((zn - z5) * x["d"]) < -0.5).astype(float)                   # lost 0.5σ toward the line in 5s
    F["far_against"] = (x["far"].map(SIDE).fillna(0) != x["d"]).astype(float)
    F["all_off"] = (x["all"].map(SIDE).fillna(0) != x["d"]).astype(float)
    F["lean_against"] = (x["q5"].map(fs.LEAN_SIDE).fillna(0) == -x["d"]).astype(float)
    F["oi_against"] = (x["oi_dir_near"].fillna(0) == -x["d"]).astype(float)
    F["turn_spike"] = (x["turn_z_all"] >= 2).astype(float)
    F["vol_up"] = ((x["vol21_all"] / x["vol63_all"]) >= 1.3).astype(float)
    x["left5"] = (x["rem"] < 5).astype(float).where(x["rem"].notna())
    print(f"\n(b) while near + next still LONG/SHORT ({len(x):,} stock-days): sign on -> share | label leaves in 5 "
          "on / off | signed net 5s bp on (t per day) | halves t")
    for c in F:
        on = F[c] == 1
        bp, t, _ = tday(x.loc[on, "x5"] * x.loc[on, "d"], x.loc[on, "trade_date"])
        # versus the same day's other trend-days (sign off), per day
        dd = (x["x5"] * x["d"]).groupby([x["trade_date"], on]).mean().unstack()
        diff = (dd.get(True) - dd.get(False)).dropna()
        tt = diff.mean() / diff.std() * np.sqrt(len(diff)) if len(diff) > 30 else np.nan
        hv = []
        for lo, hi in (("2023", "2024-12-31"), ("2025", "2026-12-31")):
            s = diff[(diff.index >= lo) & (diff.index <= hi)]
            hv.append(round(s.mean() / s.std() * np.sqrt(len(s)), 1) if len(s) > 30 else np.nan)
        print(f"   {c:13s} {on.mean():5.1%} | {x.loc[on, 'left5'].mean():.0%} / {x.loc[~on, 'left5'].mean():.0%} | "
              f"{bp:+6.1f} bp, vs same-day others {diff.mean() * 1e4:+6.1f} bp (t {tt:+.1f}) | {hv}")
    return x, F


def walk_forward(x, F):
    X = F.copy()
    X["lhead"] = np.log1p((x["z_near"].abs() - fs.DEAD).clip(0, 6))
    yrs = sorted(x["trade_date"].dt.year.unique())
    out = []
    for y in yrs[1:]:
        tr = x["trade_date"].dt.year < y
        te = x["trade_date"].dt.year == y
        for name, yv in (("label leaves in 5", x["left5"]), ("price turns in 5", ((x["x5"] * x["d"]) < 0).astype(float).where(x["x5"].notna()))):
            m = tr & yv.notna()
            b = fs.logit_fit(X[m].to_numpy(float), yv[m].to_numpy(float))
            sc = np.column_stack([np.ones(te.sum()), X[te].to_numpy(float)]) @ b
            out.append((y, name, auc(yv[te], sc), int(te.sum())))
    print("\n(c) walk-forward AUC (0.50 = coin flip)")
    for name in ("label leaves in 5", "price turns in 5"):
        print("   " + name + ": " + ", ".join(f"{y} {a:.3f}" for y, n, a, _ in out if n == name))
    return X


def trading(jf):
    print("\n(d) trading the label, full daily series, market-netted, 0.10% per unit change  (%/yr, t per day)")
    j = jf.copy()
    g = j.groupby("symbol", sort=False)
    base = j["joint"].map(SIDE).fillna(0.0)
    zn = j["z_near"].astype(float)
    z5 = g["z_near"].shift(5).astype(float)
    warn = (((zn.abs() - fs.DEAD) < 0.25) & (((zn - z5) * base) < -0.5)) | (j["all"].map(SIDE).fillna(0) != base)
    held2 = (j["run_n"] >= 2)
    rules = {
        "hold joint label": base,
        "flat on warning": base.where(~warn, 0.0),
        "reverse on warning": base.where(~warn, -base),
        "2-session confirmation": base.where(held2, np.nan).groupby(j["symbol"]).ffill().fillna(0.0),
    }
    for name, pos in rules.items():
        pos = pos.astype(float)
        chg = (pos - pos.groupby(j["symbol"]).shift().fillna(0.0)).abs()
        pnl = pos * j["x_next"] - chg * COST
        ok = j["x_next"].notna()
        day = pnl[ok].groupby(j.loc[ok, "trade_date"]).mean()
        gross = (pos * j["x_next"])[ok].groupby(j.loc[ok, "trade_date"]).mean()
        print(f"   {name:34s} gross {gross.mean() * 252 * 100:+6.1f}%/yr (t {gross.mean() / gross.std() * np.sqrt(len(gross)):+.1f})"
              f"  net {day.mean() * 252 * 100:+6.1f}%/yr (t {day.mean() / day.std() * np.sqrt(len(day)):+.1f})"
              f"  turnover {chg[ok].mean():.2f}/day")


if __name__ == "__main__":
    jf = load()
    print(f"stock-days {len(jf):,}, {jf['trade_date'].min():%d %b %Y} -> {jf['trade_date'].max():%d %b %Y}")
    transitions(jf)
    x, F = features(jf)
    walk_forward(x, F)
    trading(jf)
