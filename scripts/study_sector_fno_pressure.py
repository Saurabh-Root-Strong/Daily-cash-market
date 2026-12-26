"""
Sector Performance's 'Near / Next futures | options | pressure': does the percentage (the futures board's pressure model
scored on each row's own F&O basket) say how long that futures label lasts? Fixed before running (25 Dec 2026).

Every 10th session from Jan 2023, exactly as the page builds it that day: members, weights and the model fit are point in
time. Outcome = the label the PAGE shows 10 sessions later (the next sampled day, with that day's own members).
Near month only: near and next carry the same label 97% of the time (study_sector_fno.py).
Pass: AUC >= 0.60 in both halves, and each band's held share within 0.07 of the average percentage shown.

RESULT (25 Dec 2026, 99 sessions): PASS on both levels.
  sectors     n 1,576  AUC .693 (2023-24 .656, 2025-26 .726); shown -> held .40->.40, .58->.57, .72->.71, .86->.88
  subsectors  n 3,559  AUC .694 (.688 / .698);                shown -> held .41->.39, .58->.57, .72->.70, .86->.86
  2-3 stock baskets: AUC .656 / .687, still calibrated (.62->.63, .62->.61). Length of the label, not price direction.

    python scripts/study_sector_fno_pressure.py [sector] [sub]        # a level a process: about 3 minutes each
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from study_index_early_turn import auc

from src.analytics import futures_stance as fs
from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst


def main() -> None:
    fut = fs.get_panel(fs.latest_session())
    _, stocks, _ = sst.get_panel(sst.latest_session())
    names = sst._names()
    stk = fut[(fut["inst"].astype(str) == "FUTSTK") & fut["slot"].isin(["near"])]
    stk = stk[["symbol", "slot", "trade_date", "expiry", "stance", "ret1", "oi_dir", "turn"]]
    stocks = stocks[["symbol", "sector", "sub", "trade_date", "r", "w", "w_sub", "w0"]]
    days = sorted(set(stk["trade_date"].unique()) & set(stocks["trade_date"].unique()))
    days = [d for d in days if d >= pd.Timestamp("2023-01-01")][::-fs.PRESS_H][::-1]
    out = []
    for d in days:
        model, _ = fs.pressure_model(fut, d)
        since = d - pd.Timedelta(days=500)              # more than sf._BACK sessions: speed only
        f, c = (x[(x["trade_date"] <= d) & (x["trade_date"] >= since)] for x in (stk, stocks))
        for lv in sys.argv[1:] or ("sector", "sub"):
            for k, r in sf.board(f, d, sf.groups(c, d, lv), c, names, model).items():
                out += [dict(level=lv, key=str(k), day=d, slot=s, n=len(r["members"]), st=r[s], p=r[f"{s}_press"])
                        for s in ("near",) if r[s]]
    a = pd.DataFrame(out).sort_values(["level", "key", "slot", "day"])
    nxt = dict(zip(days, days[1:]))
    g = a.groupby(["level", "key", "slot"])
    a["later"] = g["st"].shift(-1).where(g["day"].shift(-1) == a["day"].map(nxt))
    side = a[a["st"].isin(["long", "short"])]
    print(f"{len(days)} sessions; LONG / SHORT cells {len(side):,}, without a percentage {side['p'].isna().sum()}; "
          f"FLAT cells with one {a.loc[a['st'] == 'flat', 'p'].notna().sum()}")
    b = side[side["p"].notna() & side["later"].notna() & (side["later"] != "no data")].copy()
    b["y"] = (b["later"] == b["st"]).astype(float)
    b["band"] = b["p"].map(fs.press_word)
    b["half"] = b["day"].dt.year >= 2025
    for lv, q in b.groupby("level"):
        print(f"\n{lv}: n {len(q):,}, held {q['y'].mean():.2f}, AUC {auc(q['y'], q['p']):.3f}; "
              + "; ".join(f"{'2025-26' if h else '2023-24'} {auc(x['y'], x['p']):.3f}" for h, x in q.groupby("half")))
        for w in ("near the flip", "fading", "holding", "firm"):
            x = q[q["band"] == w]
            print(f"    {w:14s} shown {x['p'].mean():.2f} -> held {x['y'].mean():.2f} ({len(x):,})")
        for lab, x in q.groupby(pd.cut(q["n"], [1, 3, 99], labels=["2-3 stocks", "4+"]), observed=True):
            print(f"    {lab:14s} AUC {auc(x['y'], x['p']):.3f} shown {x['p'].mean():.2f} held {x['y'].mean():.2f} ({len(x):,})")


if __name__ == "__main__":
    main()
