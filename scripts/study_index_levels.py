"""Do the Support | Resistance levels of Index Performance's table hold better than any price as far away?

    python scripts/study_index_levels.py NIFTY        (one index per run; run them side by side)

Every third session since Jan 2022. For each row's level: was it touched, and did the index CLOSE past it,
within the horizon (next 1-2 days: 2 sessions; the other rows: 10, or the contract's own expiry if sooner)?
Compared with how often the index went that far (in its own usual moves) on ALL days, same index and side.

Result, 26 Dec 2026 (408 dates, 4 indices pooled, t clustered by month): nothing. No row, source or side holds
better than a price as far away (largest |t| 1.9 of 40). Next 1-2 days, options strike: resistance touched 33
in 100 (usual 35), closed past 22 (23); support touched 38 (37), closed past 22 (23). Once touched, about 6 in
10 were closed past. Reading the nearest expiry alone gave the same as the whole book.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analytics import index_levels as il                      # noqa: E402
from src.analytics import options_board as ob                     # noqa: E402
from src.data.repository import query_dataframe as q              # noqa: E402

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
LOT = {"NIFTY": 50, "BANKNIFTY": 15, "FINNIFTY": 40, "MIDCPNIFTY": 75}


def main(sym: str) -> None:
    fut = q("""SELECT trade_date, expiry_date expiry, high_price high, low_price low, close_price AS close,
                      open_interest oi, chg_in_oi chg FROM fno_bhavcopy WHERE symbol=? AND instrument='FUTIDX'""", [sym])
    opt = q("""SELECT trade_date, expiry_date expiry, strike_price K, option_type side, open_interest oi
               FROM fno_bhavcopy WHERE symbol=? AND instrument='OPTIDX' AND open_interest>0""", [sym])
    for d in (fut, opt):
        for c in ("trade_date", "expiry"):
            d[c] = pd.to_datetime(d[c]).astype("datetime64[ns]")
    ix = ob._spot_frame(sym, "2021-10-01", "2030-01-01")
    days = [d for d in sorted(fut["trade_date"].unique()) if d in ix.index]
    pos = {d: i for i, d in enumerate(ix.index)}
    H, L, C = (ix[c].where(ix[c] > 0, ix["close"]).to_numpy() for c in ("high", "low", "close"))
    vol = pd.Series(np.log(C)).diff().rolling(il.VOL_N).std().to_numpy()
    fwd = {}
    for h in range(1, 11):          # furthest high / low / close over the next h sessions, in usual moves
        m = np.full((len(C), 4), np.nan)
        for i in range(len(C) - h):
            if np.isfinite(vol[i]):
                s, w = vol[i] * np.sqrt(h), slice(i + 1, i + 1 + h)
                m[i] = [np.log(H[w].max() / C[i]) / s, np.log(C[w].max() / C[i]) / s,
                        -np.log(L[w].min() / C[i]) / s, -np.log(C[w].min() / C[i]) / s]
        fwd[h] = m
    by = dict(list(opt.groupby("trade_date")))
    fd = fut.sort_values("trade_date")
    base_i = [pos[d] for d in days]
    srt = {(h, a): np.sort(m[base_i, a][np.isfinite(m[base_i, a])]) for h, m in fwd.items() for a in range(4)}

    def usual(h, a, dist):                      # share of ALL days that went at least this far
        x = srt[(h, a)]
        return 1 - np.searchsorted(x, dist) / len(x)
    rec = []
    for d in days[10::3]:
        i = pos[d]
        if d not in by or not np.isfinite(vol[i]):
            continue
        f = fd[(fd["trade_date"] <= d) & (fd["trade_date"] > d - pd.Timedelta(days=130))]
        o, x = by[d], ix.iloc[:i + 1]
        o = o[o["expiry"] > d]
        got = il.rows(d, f, o, x, LOT[sym])
        exps = [k for k in got if not isinstance(k, str)]
        near = o[o["expiry"] == o["expiry"].min()] if len(o) else o
        for key, r in got.items():
            slot = key if isinstance(key, str) else ("near", "next", "far")[min(exps.index(key), 2)]
            h = 2 if key == "short" else 10
            if not isinstance(key, str):
                h = min(h, sum(1 for t in ix.index[i + 1:i + 12] if t <= key))
            if h < 1 or i + h >= len(C):
                continue
            v = {"options": {k: r[k]["opt"] for k in ("sup", "res")},
                 "futures": {k: r[k]["fut"] for k in ("sup", "res")}}
            if key == "short":
                p = il.pick(near, None, r["spot"], LOT[sym], r["reach"])
                v["options, nearest expiry"] = {k: p[k]["opt"] for k in ("sup", "res")}
            for name, p in v.items():
                for side, a in (("res", 0), ("sup", 2)):
                    z = p.get(side)
                    if not z:
                        rec.append((d, slot, name, side, h, *[np.nan] * 5))
                        continue
                    dist = abs(np.log(z / r["spot"])) / (vol[i] * np.sqrt(h))
                    m = fwd[h]
                    rec.append((d, slot, name, side, h, dist, float(m[i, a] >= dist), float(m[i, a + 1] >= dist),
                                usual(h, a, dist), usual(h, a + 1, dist)))
    t = pd.DataFrame(rec, columns="day slot rule side h dist touch past b_touch b_past".split())
    t["sym"] = sym
    if OUT:
        t.to_parquet(OUT / f"lv_{sym}.parquet")
    show(t)


def show(t: pd.DataFrame) -> None:
    t = t.assign(m=pd.to_datetime(t["day"]).dt.to_period("M"))
    out = []
    for k, g in t.groupby(["slot", "rule", "side"]):
        e = g.dropna(subset=["dist"])
        if len(e) < 30:
            continue
        def tt(x):                      # month-clustered
            s = x.groupby(e["m"]).sum()
            return x.sum() / np.sqrt((s ** 2).sum())
        dt, dp = (e["touch"] - e["b_touch"]), (e["past"] - e["b_past"])
        hit = e[e["touch"].astype(bool)]
        out.append((*k, len(e), len(e) / len(g), e["dist"].median(), e["touch"].mean(), e["b_touch"].mean(), tt(dt),
                    e["past"].mean(), e["b_past"].mean(), tt(dp), hit["past"].mean(),
                    hit["b_past"].sum() / hit["b_touch"].sum()))
    print(pd.DataFrame(out, columns="slot rule side n shown dist touch b_touch t past b_past t2 past|touch base".split())
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
