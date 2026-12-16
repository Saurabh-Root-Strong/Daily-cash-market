"""Options Analysis "Expiry by expiry" table: is any column a call? (15 Dec 2026)

Replays every index-option contract 2022-01 .. today with the page's own code
(options_stance.expiry_read), one row per session and slot (this week / current / next / far
month / most OI beyond), then measures each column against what the index did:
  * "Positions say" (pre-registered: 5-session net share of contracts helping vs pushing,
    |share| >= 0.15 on the 17 strikes nearest the money) -> index to expiry, and 5 sessions on.
  * continuous columns (flows, PCR, PCR change, skew, max pain gap, wall position) -> same.
  * the straddle range: how often expiry landed inside, by slot and by options' price vs
    recent moves (IV / realised volatility).
Overlapping rows (same month, several slots) are clustered by calendar month for t-stats.

    venv\\Scripts\\python scripts/study_options_stance.py [build|report]
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analytics import options_stance as os_  # noqa: E402

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50")
OUT = os_._study_dir() / "study_rows.parquet"


def build():
    parts = []
    for s in SYMS:
        a = os_.study_rows(s)
        print(s, len(a), flush=True)
        parts.append(a)
    p = pd.concat(parts, ignore_index=True)
    p.to_parquet(OUT, index=False)
    print("saved", OUT, len(p))


def _ct(x: pd.Series, month: pd.Series) -> tuple:
    """Mean and month-clustered t of x."""
    m = x.groupby(month).mean().dropna()
    if len(m) < 6:
        return np.nan, np.nan
    return float(x.mean()), float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))


def report():
    p = pd.read_parquet(OUT)
    p["month"] = pd.to_datetime(p["day"]).dt.to_period("M")
    base = p["F"].where(p["F"].notna(), p["spot"])
    p["r_exp"] = p["c_exp"] / p["spot"] - 1
    p["r_expF"] = p["c_exp"] / base - 1          # against the level the options priced (carry out)
    p["r5"] = p["c5"] / p["spot"] - 1
    p["r1"] = p["c1"] / p["spot"] - 1
    print("rows", len(p), p["day"].min(), p["day"].max())
    print(p.groupby(["symbol", "slot"]).size().unstack().fillna(0).astype(int))

    print("\n== Positions say (pre-registered) — hit vs base, to expiry (vs options' level) and 5 sessions ==")
    for (nm, g) in [("ALL", p), *list(p.groupby("slot")), *list(p.groupby("symbol"))]:
        for out_col in ("r_expF", "r5"):
            z = g.dropna(subset=[out_col])
            z = z[z["stance"].isin(["bullish", "bearish"])]
            if len(z) < 30:
                continue
            sgn = np.where(z["stance"] == "bullish", 1, -1)
            hit = (np.sign(z[out_col]) == sgn).astype(float)
            # base: how often the index went that way at all (drift), same rows
            up = (z[out_col] > 0).astype(float)
            basehit = np.where(sgn > 0, up.mean(), 1 - up.mean())
            m, t = _ct(hit - basehit, z["month"])
            ls = pd.Series(sgn * z[out_col].to_numpy(), index=z.index)
            mr, tr = _ct(ls, z["month"])
            nb = int((sgn > 0).sum())
            print(f"{nm:11s} {out_col:6s} n {len(z):5d} (bull {nb}, bear {len(z) - nb}) hit {hit.mean():.3f} "
                  f"base {np.mean(basehit):.3f} edge {m:+.3f} t {t:+.2f} | signed ret {mr * 1e4:+.1f}bp t {tr:+.2f}")

    print("\n== Continuous columns: rank IC with index move (month-clustered t) ==")
    p["d_pcr"] = p["pcr"] - p["pcr_prev"]
    p["mp_gap"] = p["max_pain"] / base - 1
    cols = ["flow5", "flow1", "pcr", "d_pcr", "skew", "mp_gap", "wall_pos", "iv_rv"]
    for slot, g in [("ALL", p), *list(p.groupby("slot"))]:
        for out_col in ("r_expF", "r5"):
            line = []
            for c in cols:
                z = g.dropna(subset=[c, out_col])
                if len(z) < 100:
                    line.append(f"{c} —")
                    continue
                # rank within symbol, product per row, clustered by month
                a = z.groupby("symbol")[c].rank(pct=True) - 0.5
                b = z.groupby("symbol")[out_col].rank(pct=True) - 0.5
                m, t = _ct(a * b * 12, z["month"])
                line.append(f"{c} {m:+.3f}(t{t:+.1f})")
            print(f"{slot:5s} {out_col:6s} " + " ".join(line))

    print("\n== Straddle range to expiry: inside? ==")
    z = p.dropna(subset=["c_exp", "straddle", "F"]).copy()
    z["ratio"] = (z["c_exp"] / z["F"] - 1).abs() / (z["straddle"] / z["F"])
    for (nm, g) in [("ALL", z), *list(z.groupby("slot")), *list(z.groupby("symbol"))]:
        print(f"{nm:11s} n {len(g):5d} inside {(g.ratio <= 1).mean():.3f}  needs for 80%: {g.ratio.quantile(.8):.2f}x "
              f" median {g.ratio.median():.2f}")
    z = z.dropna(subset=["iv_rv"])
    z["ivq"] = pd.qcut(z["iv_rv"], 3, labels=["low", "mid", "high"])
    print("by IV / realised vol tercile (cuts", np.round(z["iv_rv"].quantile([1 / 3, 2 / 3]).to_numpy(), 2), ")")
    for (q, g) in z.groupby("ivq"):
        print(f"  {q:5s} n {len(g):5d} inside {(g.ratio <= 1).mean():.3f} median ratio {g.ratio.median():.2f}")
    for cut in (0.85, 1.0, 1.25):
        lo, hi = z[z.iv_rv < cut], z[z.iv_rv >= cut]
        print(f"  iv/rv < {cut}: n {len(lo)} inside {(lo.ratio <= 1).mean():.3f} | >= : n {len(hi)} inside {(hi.ratio <= 1).mean():.3f}")

    print("\n== Max pain pull (last 3 sessions, gap > 0.5%) ==")
    z = p.dropna(subset=["c_exp", "max_pain"])
    z = z[(z["left"] <= 3) & (z["mp_gap"].abs() > 0.005)]
    print(len(z), "toward max pain", (np.sign(z["c_exp"] - base[z.index]) == np.sign(z["mp_gap"])).mean())


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
