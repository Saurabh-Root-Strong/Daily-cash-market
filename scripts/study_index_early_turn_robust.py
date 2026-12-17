"""
Robustness for study_index_early_turn.py (run that first: it saves the frame).

  E  walk-forward AUC for 'the OPPOSITE side appears within 10 sessions': pressure alone vs + sign
  F  sign on vs off with CONTINUOUS logit(pressure) control, SE clustered by CALENDAR MONTH (the 4
     indices share members and dates, so they are not independent), each half separately
  G  fair lead: sign on in ANY of the 5 sessions before an exit vs ANY of 5 sessions before a day that
     did NOT change label in the next 10 (same-width windows) -> precision / recall
  H  what the price did AFTER the label actually left LONG/SHORT (the turn itself), 5 / 10 sessions,
     signed by the OLD side: is the turn something to act on, or is the move already done?
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from scripts.study_index_early_turn import auc, cluster_ols, logit

F = Path(__file__).resolve().parents[1] / "data" / "futures_stance" / "early_turn_frame.parquet"
SIGNS = ["tail_off", "ew_off", "top_off", "n_off", "breadth", "breadth5"]


def on_of(df, s):
    x = df[s]
    if s in ("breadth", "breadth5"):
        return (x < 0).astype(float).where(x.notna())
    if s == "n_off":
        return (x >= 2).astype(float).where(x.notna())
    return x


def test_e(df, label):
    print(f"\nE · walk-forward AUC, OPPOSITE side within 10 sessions — {label}")
    base = df.dropna(subset=["press", "opp10"])
    years = sorted(base["trade_date"].dt.year.unique())
    for s in ["press"] + SIGNS:
        ys, ps = [], []
        for y in years[1:]:
            tr = base[base["trade_date"].dt.year < y].copy()
            te = base[base["trade_date"].dt.year == y].copy()
            tr["on"], te["on"] = on_of(tr, s) if s != "press" else 0, on_of(te, s) if s != "press" else 0
            tr, te = tr.dropna(subset=["on"]), te.dropna(subset=["on"])
            if len(tr) < 150 or len(te) < 20:
                continue
            cols = lambda d: np.column_stack([logit(d["press"])] + ([d["on"]] if s != "press" else []))
            b = fs.logit_fit(cols(tr), tr["opp10"].to_numpy())
            p = 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(te)), cols(te)]) @ b, -30, 30)))
            ys.append(te["opp10"].to_numpy()); ps.append(p)
        yy, pp = np.concatenate(ys), np.concatenate(ps)
        print(f"  {s:9s} n {len(yy):5d}  AUC {auc(yy, pp):.3f}")


def test_f(df, label):
    print(f"\nF · on vs off, logit(pressure) controlled, SE clustered by calendar month — {label}")
    df = df.dropna(subset=["press"]).copy()
    g = df["trade_date"].dt.to_period("M").astype(str)
    half = np.where(df["trade_date"] < pd.Timestamp("2025-01-01"), "2023-24", "2025-26")
    for s in SIGNS:
        on = on_of(df, s)
        line = f"  {s:9s} on {np.nanmean(on):5.1%} "
        for y in ("chg10", "opp10", "fwd10"):
            X = np.column_stack([np.ones(len(df)), on, logit(df["press"])])
            b, se, G = cluster_ols(df[y], X, g)
            k = 100 if y.startswith("fwd") else 1
            hs = []
            for h in ("2023-24", "2025-26"):
                m = (half == h) & (df["trade_date"].dt.year >= 2023)
                bh, sh, _ = cluster_ols(df.loc[m, y], X[m], g[m])
                hs.append(f"{bh[1] * k:+.2f}")
            line += f"| {y} {b[1] * k:+.3f} t {b[1] / se[1]:+.2f} ({'/'.join(hs)}) "
        print(line + f"| months {G}")


def test_g(full, label):
    print(f"\nG · same-width windows: sign on in any of the 5 sessions before — {label}")
    for s in ["tail_off", "ew_off", "top_off"]:
        tp = fn = fp = tn = 0
        for sym, a in full.groupby("sym"):
            a = a.sort_values("trade_date").reset_index(drop=True)
            on = (a[s] == 1).astype(int)
            win = on.rolling(5, min_periods=5).max()           # any of the last 5 sessions, incl. today
            st = a["stance"].to_numpy()
            for i in range(5, len(a) - 1):
                if st[i] not in ("long", "short") or not np.isfinite(win.iloc[i]):
                    continue
                exits = st[i + 1] != st[i]                     # label leaves at the next session
                held = a["any10"].iloc[i] == 0
                if not exits and not held:
                    continue
                w = bool(win.iloc[i])
                if exits:
                    tp += w; fn += not w
                else:
                    fp += w; tn += not w
        rec = tp / max(tp + fn, 1)
        far = fp / max(fp + tn, 1)
        base = (tp + fn) / max(tp + fn + fp + tn, 1)
        prec = tp / max(tp + fp, 1)
        print(f"  {s:9s} caught {rec:5.1%} of next-day exits · on before {far:5.1%} of calm days · "
              f"when on, exit next day {prec:5.1%} (base {base:5.1%})")


def test_h(full):
    print("\nH · the turn itself: price after the label LEFT LONG/SHORT, signed by the old side")
    rows = []
    for sym, a in full.groupby("sym"):
        a = a.sort_values("trade_date").reset_index(drop=True)
        r = a["ret1"].astype(float).fillna(0.0).to_numpy()
        st = a["stance"].to_numpy()
        for i in range(1, len(a) - 10):
            if st[i - 1] in ("long", "short") and st[i] != st[i - 1]:
                d = 1 if st[i - 1] == "long" else -1
                rows.append({"sym": sym, "date": a["trade_date"].iloc[i], "to": st[i],
                             "f5": r[i + 1:i + 6].sum() * d, "f10": r[i + 1:i + 11].sum() * d,
                             "b10": r[i - 9:i + 1].sum() * d})
    t = pd.DataFrame(rows)
    t["m"] = t["date"].dt.to_period("M").astype(str)
    for to, g in t.groupby("to"):
        for c in ("b10", "f5", "f10"):
            b, se, G = cluster_ols(g[c], np.ones((len(g), 1)), g["m"])
            print(f"  left to {to:6s} n {len(g):4d} · {c}: {b[0] * 100:+.2f}% t {b[0] / se[0]:+.2f}")


def main():
    df = pd.read_parquet(F)
    df = df[df["trade_date"].dt.year >= 2023] if "--recent" in sys.argv else df
    test_e(df, "4 indices")
    test_e(df[df["sym"] == "NIFTY"], "Nifty")
    test_f(df, "4 indices")
    test_f(df[df["sym"] == "NIFTY"], "Nifty")
    full = pd.read_parquet(F.with_name("early_turn_full.parquet"))
    test_g(full, "4 indices")
    test_h(full)


if __name__ == "__main__":
    main()
