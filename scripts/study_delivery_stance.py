"""
Sector Performance's 'Delivery stance': does it say where price goes, how long does it last, and do some stocks
need delivery while others do not?

  A  direction: next 10 sessions against the same day's average basket (stocks: their sector), LONG minus SHORT.
     Bought at the NEXT close: NSE publishes delivery in the evening. Newey-West t, 2018-22 / 2023-26. Beside it the
     same rule without delivery (every day counted as a usual one), and the split by Master stance.
  B  the percentage: refit each January on earlier readings, AUC and shown -> held.
  C  single stocks: is 'moves on delivery' a lasting trait, and does it change what follows?

RESULT (26 Dec 2026, 14 seconds): in delivery_stance above STUDY. LONG sectors and subsectors beat SHORT ones by 0.3 to
0.4% over 10 sessions, and so did the same rule with delivery taken out: the price move does it. Single stocks: nothing.
B holds (AUC .82 to .83, LONG and SHORT alike). C: on big up days delivery % is usually BELOW normal (-8 points), and which stocks jump
without delivery is a lasting trait (rank corr .45), but high delivery on such a day did not change the next 10
sessions for either kind. Look-back tried 3, 5, 10, 15, 21, 42, 63: 10 pointed the right way in both halves; a
sector's own best length in 2018-22 was the best again in 2023-26 for 12% of sectors (chance 17%).

    python scripts/study_delivery_stance.py
"""
from __future__ import annotations

import glob
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.analytics import delivery_stance as ds
from src.analytics.sector_stance import EXCLUDE, SEP

warnings.filterwarnings("ignore")


def nw(v, L=11) -> str:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    e = v - v.mean()
    s = (e * e).mean() + 2 * sum((1 - k / (L + 1)) * (e[k:] * e[:-k]).mean() for k in range(1, L + 1))
    return f"{v.mean() * 1e4:+4.0f}bp t {v.mean() / np.sqrt(s / len(v)):+.1f}"


def auc(p, y) -> float:
    r = pd.Series(p).rank().to_numpy()
    a = y == 1
    return float((r[a].sum() - a.sum() * (a.sum() + 1) / 2) / (a.sum() * (~a).sum()))


def ahead(r: np.ndarray, h=10) -> np.ndarray:
    c = np.nan_to_num(r).cumsum(0)
    o = np.full(c.shape, np.nan)
    o[:-(h + 1)] = c[h + 1:] - c[1:-h]
    return np.where(np.isfinite(r), o, np.nan)


def main() -> None:
    f = sorted(glob.glob(str(ROOT / "data/sector_stance/stocks_v*.parquet")))[-1]
    s = pd.read_parquet(f, columns=["symbol", "sector", "sub", "trade_date", "r", "turn", "deliv_per", "w", "w_sub", "w0"])
    days, syms, t = ds.tables(s, ("r", "turn", "deliv_per", "w", "w_sub", "w0"))
    last = s.drop_duplicates("symbol", keep="last")
    last.index = last["symbol"].astype(str)
    del s
    sec = last["sector"].astype(str).reindex(syms).to_numpy()
    sub = (last["sector"].astype(str) + SEP + last["sub"].astype(str)).reindex(syms).to_numpy()
    r = t["r"]
    x = ds.daily(r, t["turn"], t["deliv_per"])
    x0 = np.clip(r / ds._roll(r, ds.USUAL, ds.MOVE_MIN, "std"), -1, 1)
    h1 = np.asarray(days < pd.Timestamp("2023-01-01"))
    yr = days.year.to_numpy()
    sr = ds.basket(r, t["w"], sec, days)
    fits = sec_fits = None
    for lv, g, w, mn in (("sector", sec, t["w"], 5), ("sub", sub, t["w_sub"], 4), ("stock", None, None, 1)):
        if lv == "stock":
            liq = (t["w"] > 0) & (t["w0"] >= 5)
            fr = ds.frame(pd.DataFrame(x, index=days))
            f0 = ds.frame(pd.DataFrame(x0, index=days))
            ret, ok = r, liq & ~np.isin(sec, EXCLUDE)
            y = ahead(np.where(np.isfinite(r), r - sr.reindex(columns=sec).to_numpy(), np.nan))
        else:
            b = ds.basket(x, w, g, days)
            fr, f0 = ds.frame(b), ds.frame(ds.basket(x0, w, g, days))
            ret = ds.basket(r, w, g, days).to_numpy()
            nn = np.column_stack([((w > 0) & (g == c)[None, :]).sum(1) for c in b.columns])
            ok = (nn >= mn) & ~np.array([c.split(SEP)[0] in EXCLUDE for c in b.columns])[None, :]
            y = ahead(np.where(ok, ret, np.nan))
            y = y - np.nanmean(y, 1, keepdims=True)
        y_stock = y
        side = np.where(ok, fr["side"], np.nan)
        m21 = pd.DataFrame(ret).rolling(21, min_periods=15).sum()
        mz = ((m21 - m21.rolling(252, min_periods=126).mean()) / m21.rolling(252, min_periods=126).std()).to_numpy()
        ms = np.where(np.isfinite(mz), np.where(np.abs(mz) < .25, 0, np.sign(mz)), np.nan)

        def ls(a, b):
            d = np.nanmean(np.where(a, y, np.nan), 1) - np.nanmean(np.where(b, y, np.nan), 1)
            return f"{nw(d[h1])} | {nw(d[~h1])}"
        k = np.isfinite(side) & np.isfinite(ms)
        print(f"A {lv:6s} n {k.sum():,}  LONG {np.mean(side[k] == 1):.0%} SHORT {np.mean(side[k] == -1):.0%} FLAT "
              f"{np.mean(side[k] == 0):.0%}  same as Master {np.mean(side[k] == ms[k]):.0%}, opposite {np.mean(side[k] * ms[k] == -1):.0%}")
        s0 = np.where(ok, f0["side"], np.nan)
        print("    LONG - SHORT              ", ls(side == 1, side == -1))
        print("    same rule, no delivery    ", ls(s0 == 1, s0 == -1))
        print("    Master LONG: delivery L-S ", ls((ms == 1) & (side == 1), (ms == 1) & (side == -1)))
        print("    Master SHORT: delivery L-S", ls((ms == -1) & (side == 1), (ms == -1) & (side == -1)))
        # B. each level its own fit, as the page does; the side is in it
        P, H0, K0 = np.full(side.shape, np.nan), fr["head"].to_numpy(), fr["keep"].to_numpy()
        tr = ds.teach(fr, pd.DataFrame(ok, index=days, columns=fr["side"].columns))
        fits = {q: ds.model(tr, pd.Timestamp(f"{q - 1}-12-31")) for q in range(2020, 2027)}
        sec_fits = fits if lv == "sector" else sec_fits
        for q, c in fits.items():
            P[yr == q] = ds.press(H0[yr == q], K0[yr == q], fr["side"].to_numpy()[yr == q], c)
        yy, lab = np.where(ok, fr["held"], np.nan), fr["side"].to_numpy()
        z0 = np.isfinite(P) & np.isfinite(yy) & (lab == 0)
        q = np.digitize(P[z0], np.quantile(P[z0], [.2, .4, .6, .8]))
        print(f"B {lv:6s} FLAT n {z0.sum():,} AUC {auc(P[z0], yy[z0]):.3f}  " + "  ".join(
            f"{P[z0][q == k].mean():.0%}->{yy[z0][q == k].mean():.0%}" for k in range(5)))
        yy = np.where(lab == 0, np.nan, yy)
        m = np.isfinite(P) & np.isfinite(yy)
        q = np.digitize(P[m], [.35, .5, .65, .8])
        print(f"B {lv:6s} n {m.sum():,} AUC {auc(P[m], yy[m]):.3f}  " + "  ".join(
            f"{P[m][q == z].mean():.0%}->{yy[m][q == z].mean():.0%}" for z in range(5)) + "  " + "  ".join(
            f"{w} {P[k].mean():.0%}->{yy[k].mean():.0%}" for w, k in (("LONG", m & (side == 1)), ("SHORT", m & (side == -1)))))
    # D. Index Performance's baskets: today's members and weights applied back (they say how long a label lasts there)
    from src.analytics import index_stance as xs, sector_index as si
    X = pd.DataFrame(x, index=days, columns=[str(c) for c in syms])
    R = pd.DataFrame(r, index=days, columns=X.columns)
    day, W = days[-1].date(), {}
    for c in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", *si.SECTORS):
        for sp in ("size", "owner"):
            b = xs.basket(day, c, sp)
            for k, v in (b.get("buckets") or {}).items():
                W[(c, k)] = (b.get("cap") or {}).get(k) or dict.fromkeys(v, 1.0)
    fr = ds.frame(pd.DataFrame({k: ds.fixed_basket(X, w) for k, w in W.items()}))
    ret = pd.DataFrame({k: ds.fixed_basket(R, w) for k, w in W.items()}).to_numpy()
    y4, side = ahead(ret), fr["side"].to_numpy()
    H0, K0, yy, P = fr["head"].to_numpy(), fr["keep"].to_numpy(), fr["held"].to_numpy(), np.full(side.shape, np.nan)
    for q, c in sec_fits.items():
        P[yr == q] = ds.press(H0[yr == q], K0[yr == q], side[yr == q], c)
    z0 = np.isfinite(P) & np.isfinite(yy) & (side == 0)
    q = np.digitize(P[z0], np.quantile(P[z0], [.2, .4, .6, .8]))
    print(f"D FLAT n {z0.sum():,} AUC {auc(P[z0], yy[z0]):.3f}  " + "  ".join(
        f"{P[z0][q == k].mean():.0%}->{yy[z0][q == k].mean():.0%}" for k in range(5)))
    yy = np.where(side == 0, np.nan, yy)
    idx = np.array([k[0] in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY") for k in W])
    for tag, cols in (("index buckets", idx), ("F&O sector baskets", ~idx), ("all", np.ones(len(idx), bool))):
        m = np.isfinite(P) & np.isfinite(yy) & cols[None, :]
        q = np.digitize(P[m], [.35, .5, .65, .8])
        d = np.nanmean(np.where((side != 0) & cols[None, :], y4 * side, np.nan), 1)
        print(f"D {tag} ({cols.sum()}) n {m.sum():,} AUC {auc(P[m], yy[m]):.3f}  " + "  ".join(
            f"{P[m][q == z].mean():.0%}->{yy[m][q == z].mean():.0%}" for z in range(5))
            + "  " + "  ".join(f"{w} {P[k].mean():.0%}->{yy[k].mean():.0%}" for w, k in (
                ("LONG", m & (side == 1)), ("SHORT", m & (side == -1))))
            + f" | next 10 sessions on its side {nw(d[h1])} | {nw(d[~h1])}")
    a4 = np.array([k[0] in si.SECTORS and k[1].startswith("All") for k in W])
    e = y4 - np.nanmean(np.where(a4, y4, np.nan), 1, keepdims=True)
    d = np.nanmean(np.where((side == 1) & a4, e, np.nan), 1) - np.nanmean(np.where((side == -1) & a4, e, np.nan), 1)
    print(f"D 'All' rows of the F&O sectors against each other ({a4.sum()}), LONG - SHORT {nw(d[h1])} | {nw(d[~h1])}")
    # C
    p = np.where(liq, np.clip(t["deliv_per"], 0, 100), np.nan)
    dp = p - ds._roll(p, 63, 40, "mean")
    big = np.where(liq, r, np.nan) > 1.5 * ds._roll(np.where(liq, r, np.nan), 63, 40, "std")

    def trait(m):
        v = np.where(m[:, None] & big, dp, np.nan)
        return np.where(np.isfinite(v).sum(0) >= 25, np.nanmean(v, 0), np.nan)
    a, b = trait(h1), trait(~h1)
    k = np.isfinite(a) & np.isfinite(b)
    c = pd.Series(a[k]).rank().corr(pd.Series(b[k]).rank())
    y = y_stock
    print(f"C big up days: delivery % against usual {np.nanmean(b):+.1f} pts (one stock in ten under {np.nanpercentile(b, 10):+.1f}, "
          f"one in ten over {np.nanpercentile(b, 90):+.1f}); same stocks in both halves: rank corr {c:.2f}, {k.sum()} stocks")
    for tag, cols in (("all", np.ones(len(a), bool)), ("stocks whose jumps came WITH delivery 2018-22", a > np.nanmedian(a)),
                      ("stocks whose jumps came without it", a <= np.nanmedian(a))):
        q = big & cols[None, :]
        d = np.nanmean(np.where(q & (dp > 5), y, np.nan), 1) - np.nanmean(np.where(q & (dp < -5), y, np.nan), 1)
        print(f"C big up day, high minus low delivery %, next 10 against its sector, 2023-26, {tag}: {nw(d[~h1])}")


if __name__ == "__main__":
    main()
