"""
Weekly index study: (a) once a multi-week move starts being undone, does it go all the way more often than
luck, (b) does the index follow a stage or a weekly label?

    python scripts/study_index_weekly.py

Rules: src/analytics/index_weekly.py. One event per swing, the first week-end a stage shows. "All the way" = the
whole swing undone before a new extreme; chance = the same count after shuffling the index's own weekly moves
(`shuffled`, futures only; luck = the share already undone, a rougher guide). Index from the week's
close over the next 1 / 2 / 4 / 8 weeks, against that index's every week. The four indices move together, so
the pooled t averages them per week first. Cells printed are many: |t| under 3 = nothing.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analytics import futures_stance as fs                                      # noqa: E402
from src.analytics import index_weekly as iw                                        # noqa: E402
from src.analytics import options_board as ob                                       # noqa: E402
from src.data.repository import query_dataframe                                     # noqa: E402

SYMS = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
AHEAD = (1, 2, 4, 8)


def frames(end: date) -> dict:
    p = fs.get_panel(end)
    p = p[(p["slot"] == "all") & p["symbol"].isin(SYMS) & (p["trade_date"] <= pd.Timestamp(end))].copy()
    out = {}
    for s in SYMS:
        c = query_dataframe("SELECT trade_date, MAX(close_val) c FROM index_data WHERE index_name = ? AND trade_date >= "
                            "'2022-01-01' AND trade_date <= ? GROUP BY 1 ORDER BY 1", [ob.INDEX_NAME[s], end])
        close = pd.Series(c["c"].to_numpy(float), index=pd.to_datetime(c["trade_date"]))
        out[s] = iw.weekly(p[p["symbol"] == s], close, iw.option_flows(s, date(2022, 1, 3), end), 1.0)
    return out


def swings(v: np.ndarray, t: pd.DataFrame, stage: str) -> list[tuple]:
    """(week position, side, went all the way 1 / 0 / None, share undone at the start) per separate swing."""
    seen, out = set(), []
    for i in np.where(t["stage"] == stage)[0]:
        k = t["peak_i"].iloc[i]
        if k in seen:
            continue
        seen.add(k)
        a, b, end = v[t["start_i"].iloc[i]], v[k], None
        for x in v[i + 1:]:
            done = (b - x) / (b - a)
            if done >= 1 or done <= 0:
                end = int(done >= 1)
                break
        out.append((i, int(t["side"].iloc[i]), end, float(t["back"].iloc[i])))
    return out


def shuffled(w: pd.DataFrame, n: int = 60) -> dict:
    """% that went all the way, per stage, on the index's own weekly returns in random order."""
    rng, r = np.random.default_rng(0), np.log(w["close"]).diff().dropna().to_numpy()
    got = {"weakening": [], "turning": []}
    for _ in range(n):
        s = pd.Series(np.exp(np.r_[0, np.cumsum(rng.permutation(r))]), index=w["close"].dropna().index)
        t = iw.trend_frame(s, s)
        for k in got:
            got[k] += [x[2] for x in swings(s.to_numpy(), t, k) if x[2] is not None]
    return got


def report(name: str, ev: pd.DataFrame, W: dict) -> list[float]:
    """ev: sym, week, side (+1 = the label's own direction). Move in that direction beyond the index's usual."""
    ts, line = [], f"{name:34} n {len(ev):4}"
    for h in AHEAD:
        got = []
        for s, g in ev.groupby("sym"):
            f = 100 * (W[s]["close"].shift(-h) / W[s]["close"] - 1)
            x = f.reindex(g["week"])
            got.append(pd.DataFrame({"p": g["week"].dt.to_period("W").to_numpy(),
                                     "x": (x - f.mean()).to_numpy() * g["side"].to_numpy()}))
        x = pd.concat(got).dropna().groupby("p")["x"].mean()
        t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 5 else np.nan
        ts.append(t)
        line += f" | {h}w {x.mean():+.2f}% t {t:+.1f}"
    print(line)
    return ts


def days(end: date) -> None:
    """Single days (the ticked week's rows): does a day's label tell the next 1 / 2 / 5 sessions? Its own cell count."""
    p = fs.get_panel(end)
    got, ts = [], []
    for s in SYMS:
        c = query_dataframe("SELECT trade_date, MAX(close_val) c FROM index_data WHERE index_name = ? AND trade_date >= "
                            "'2022-01-01' AND trade_date <= ? GROUP BY 1 ORDER BY 1", [ob.INDEX_NAME[s], end])
        close = pd.Series(c["c"].to_numpy(float), index=pd.to_datetime(c["trade_date"]))
        f = p[(p["slot"] == "all") & (p["symbol"] == s) & (p["trade_date"] <= pd.Timestamp(end))]
        d = iw.daily(f, close, iw.option_flows(s, date(2022, 1, 3), end), 1.0)
        for h in (1, 2, 5):
            x = 100 * (close.shift(-h) / close - 1).reindex(d.index)
            d[f"f{h}"] = x - x.mean()
        got.append(d.assign(day=d.index))
    a, sg = pd.concat(got, ignore_index=True), {"up": 1, "down": -1}
    for name, g, side in ([(w, a[a["who"] == w], "side") for w in ("new longs", "shorts closing", "new shorts", "longs closing")]
                          + [(f"options {o}", a[a["opt"] == o], "opt") for o in sg]):
        line = f"day: {name:18} n {len(g):4}"
        for h in (1, 2, 5):
            x = (g[f"f{h}"] * g[side].map(sg)).groupby(g["day"]).mean().dropna()
            ts.append(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
            line += f" | {h}d {x.mean():+.2f}% t {ts[-1]:+.1f}"
        print(line)
    both = a[a["opt"].isin(sg) & a["side"].isin(sg)]
    print(f"{len(ts)} day cells, best t {max(ts):+.1f}, worst {min(ts):+.1f}; options on the index's side "
          f"{100 * (both['opt'] == both['side']).mean():.0f}% of {len(both)} days")


def main(end=date(2026, 12, 24)):
    W, cells = frames(end), []
    null = [shuffled(w) for w in W.values()]
    for k in ("weakening", "turning"):
        print(f"fut {k}: chance {100 * np.mean(sum((x[k] for x in null), [])):.0f}%")
    for book in ("fut", "opt"):
        for stage in ("building", "weakening", "turning"):
            ev, res = [], []
            for s, w in W.items():
                lv, sc = iw.levels(w)[book]
                ok = lv.notna()
                t = iw.trend_frame(lv[ok], sc[ok])
                for i, side, end_, back in swings(lv[ok].to_numpy(), t, stage):
                    ev.append((s, t.index[i], side))
                    if end_ is not None:
                        res.append((s, end_, back))
            r = pd.DataFrame(res, columns=["sym", "all", "luck"])
            if stage != "building":
                print(book, stage, f"{len(r)} swings, all the way {100 * r['all'].mean():.0f}%, luck {100 * r['luck'].mean():.0f}% |",
                      " ".join(f"{s} {len(g)}: {100 * g['all'].mean():.0f}/{100 * g['luck'].mean():.0f}" for s, g in r.groupby("sym")))
            cells += report(f"  {book} {stage}: the trend's own way", pd.DataFrame(ev, columns=["sym", "week", "side"]), W)
    A = pd.concat([w.assign(sym=s, week=w.index) for s, w in W.items()], ignore_index=True)
    sg = {"up": 1, "down": -1}
    for who in ("new longs", "shorts closing", "new shorts", "longs closing", ""):
        g = A[(A["who"] == who) & A["side"].isin(sg)]
        cells += report(f"week: {who or 'side, no reason'}", g.assign(side=g["side"].map(sg)), W)
    for o in ("up", "down"):
        g = A[A["opt"] == o]
        cells += report(f"week: options {'bullish' if o == 'up' else 'bearish'}", g.assign(side=sg[o]), W)
    both = A[A["opt"].isin(sg) & A["side"].isin(sg)]
    for n, g in (("agree", both[both["opt"] == both["side"]]), ("disagree, options' way", both[both["opt"] != both["side"]])):
        cells += report(f"week: futures and options {n}", g.assign(side=g["opt"].map(sg)), W)
    print(f"options on the same side as the index's own week: {100 * (both['opt'] == both['side']).mean():.0f}% of "
          f"{len(both)} weeks; corr net share vs move " + " ".join(f"{s} {w['share'].corr(w['ret']):.2f}" for s, w in W.items()))
    days(end)
    c = np.array(cells)
    print(f"{np.isfinite(c).sum()} cells, best t {np.nanmax(c):+.1f}, worst {np.nanmin(c):+.1f}")


if __name__ == "__main__":
    main()
