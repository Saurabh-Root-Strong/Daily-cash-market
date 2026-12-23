"""
HOW LONG DOES THE INDEX OPTIONS WORD LAST? ("Positions say": BULLISH / BEARISH, options_stance)

Fixed before running (23 Dec 2026). Nifty, Bank, Fin, Midcap Select, 2022-26. Two kinds of row, as on
Index Performance: one CONTRACT followed by its expiry, and the whole BOOK (every contract read that day).
Only BULLISH / BEARISH rows are scored (as the futures table leaves FLAT blank).

  outcome   the SAME word H sessions later (same contract still listed; H = 2, 5, 10)
  features  head = d x net share - FLOW_CUT          how far past the line
            keep = d x net share without the H oldest of the 5 sessions (H >= 5: today alone)
            part = share of the 5 sessions' contracts that stays in the window
  walk-forward: refit each January on outcomes KNOWN by then; scored on that year.

RESULT (23 Dec 2026)  H=2: AUC 0.727 on 10,184 readings (0.69 / 0.69 / 0.77 / 0.76 by year), calibrated
(said 39 / 58 / 72 / 83 -> happened 35 / 56 / 74 / 88). H=5: 0.498. H=10: 0.492 -> nothing. The page
uses H=2 (options_stance.OPT_PRESS_COEF = the yearly fits printed here).

    python scripts/study_options_pressure.py [folder with opt_<SYMBOL>.parquet from study_rows]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from src.analytics import options_stance as osn
from src.analytics.futures_stance import logit_fit
from study_index_early_turn import auc

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")


def book(a: pd.DataFrame) -> pd.DataFrame:
    out = []
    for d, g in a.groupby("day"):
        r = osn.book_read(g)
        out.append(dict(day=d, stance=r["word"], bull5=g["bull5"].sum(), bear5=g["bear5"].sum(),
                        bull1=g["bull1"].sum(), bear1=g["bear1"].sum()))
    return pd.DataFrame(out)


def feats(s: pd.DataFrame, cal: dict, H: int) -> pd.DataFrame:
    """One contract / book in session order -> features and the outcome H sessions on (consecutive sessions only)."""
    s = s.sort_values("day").reset_index(drop=True)
    i = s["day"].map(cal)
    d = s["stance"].map({"bullish": 1.0, "bearish": -1.0})
    k = max(1, osn.FLOW_N - H)
    b, r = s["bull1"].rolling(k).sum(), s["bear1"].rolling(k).sum()
    tot = s["bull5"] + s["bear5"]
    ok = (i.shift(-H) - i == H) & (i - i.shift(k - 1) == k - 1)
    return pd.DataFrame({"day": s["day"], "odate": s["day"].shift(-H),
                         "head": d * (s["bull5"] - s["bear5"]) / tot - osn.FLOW_CUT,
                         "keep": d * ((b - r) / (b + r).replace(0, np.nan)).fillna(0),
                         "part": ((b + r) / tot).clip(0, 1),
                         "y": (s["stance"].shift(-H) == s["stance"]).astype(float).where(ok)})[d.notna() & ok]


def main(src: Path) -> None:
    F = ["head", "keep", "part"]
    fr = {H: [] for H in (2, 5, 10)}
    for sym in SYMS:
        f = src / f"opt_{sym}.parquet"
        a = pd.read_parquet(f) if f.exists() else osn.study_rows(sym)
        a = a.drop_duplicates(["day", "expiry"])
        cal = {d: n for n, d in enumerate(sorted(a["day"].unique()))}
        bk = book(a)
        for H in fr:
            fr[H].append(feats(bk, cal, H).assign(kind="book", sym=sym))
            fr[H] += [feats(g, cal, H).assign(kind="contract", sym=sym) for _, g in a.groupby("expiry") if len(g) > H + 5]
    for H, x in fr.items():
        x = pd.concat([v for v in x if len(v)]).dropna(subset=F + ["y"])
        sc, co = [], {}
        for y in range(2023, 2028):
            tr = x[x["odate"] < pd.Timestamp(y, 1, 1)]
            co[y] = logit_fit(tr[F].to_numpy(), tr["y"].to_numpy())
            te = x[x["day"].dt.year == y]
            if len(te):
                z = np.column_stack([np.ones(len(te)), te[F]]) @ co[y]
                sc.append(te.assign(p=1 / (1 + np.exp(-z)), base=tr["y"].mean()))
        s = pd.concat(sc)
        print(f"\nH={H}: rows {len(s):,} days {s['day'].nunique()} base {s['y'].mean():.3f} AUC {auc(s['y'], s['p']):.3f} "
              f"Brier {((s.p - s.y) ** 2).mean():.4f} vs base-rate {((s.base - s.y) ** 2).mean():.4f}")
        print("   by year ", {y: round(auc(g["y"], g["p"]), 3) for y, g in s.groupby(s["day"].dt.year)})
        print("   by kind ", {k: round(auc(g["y"], g["p"]), 3) for k, g in s.groupby("kind")},
              {k: round(auc(g["y"], g["p"]), 3) for k, g in s.groupby("sym")})
        q = pd.cut(s["p"], [0, .5, .65, .8, 1.01])
        print("   said -> happened", [f"{g.p.mean():.2f}->{g.y.mean():.2f} ({len(g)})" for _, g in s.groupby(q, observed=True)])
        print("   coef", {y: [round(float(v), 3) for v in b] for y, b in co.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
