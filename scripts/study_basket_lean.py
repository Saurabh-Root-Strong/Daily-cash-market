"""
F&O sectors tab, 'Next 1-2 days' (basket_lean): does it call the next sessions, and how long does the side last?

The rule was changed by the 23 Dec 2026 audit on a construction fault (steady positions blanked real moves to FLAT),
not on returns; this re-measures the changed rule. NSE sector baskets as the tab builds them, every 3rd session 2023-26.
  A  LONG minus SHORT against the day's average sector, next 1 / 2 / 5 sessions; all, and by who is behind the move.
     Counts at |t| >= 3 with both halves |t| >= 2.
  B  the percentage: fitted on the F&O stocks' own rows (cash_lean.model), refit each January, said -> held on these futures baskets.

RESULT (40 seconds; 327 dates, 6,378 rows): numbers in basket_lean.STUDY. A: nothing passes. B: AUC .82 every year .80-.85;
said -> held .21/.21 .43/.41 .58/.59 .73/.73 .92/.90 (the cash sectors' fit instead: same AUC, top band 3 points high).

    python scripts/study_basket_lean.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from src.analytics import basket_lean as bl
from src.analytics import cash_lean as cl
from src.analytics import futures_stance as fs
from src.analytics import sector_index as si
from study_cash_lean import auc, t


def main() -> None:
    day = fs.latest_session()
    wd = bl.wide(fs.lean_frame(fs.get_panel(day)), fs.get_cash(day))
    print("returns from", wd["ret"].index.min().date(), wd["ret"].shape)
    f0 = cl.frame(wd["ret"])
    fit = {y: cl.model(f0, f"{y - 1}-12-31") for y in range(2023, day.year + 1)}
    cal, rows = wd["days"], []
    for i in range(cal.searchsorted(pd.Timestamp("2023-01-02")), len(cal) - 5, 3):
        b = {}
        for k in si.SECTORS:
            m = si.meta(k, cal[i].date())
            a = si.all_label(m) if m.get("buckets") else None
            mem = (m.get("buckets") or {}).get(a, ())
            if mem:
                b[k] = (m.get("cap") or {}).get(a) or dict.fromkeys(mem, 1.0)
        r, o = bl.tables(wd, b, cal[i + 5])                 # that day's members, followed 5 sessions on
        f = cl.frame(r)
        for k in r:
            s = f["side"][k].iloc[-6]
            if np.isfinite(s):
                x = r[k].iloc[-5:].fillna(0).to_numpy()
                rows.append((cal[i], k, s, bl.kind(s, o[k].iloc[-6]) or "flat / not known", x[0], x[:2].sum(), x.sum(),
                             f["held2"][k].iloc[-6],
                             float(cl.press(f["head"][k].iloc[-6], f["keep"][k].iloc[-6], fit[cal[i].year]))))
    d = pd.DataFrame(rows, columns=["day", "k", "side", "kind", "f1", "f2", "f5", "held", "p"])
    print(f"{d['day'].nunique()} dates, {len(d):,} rows; sides", d["side"].value_counts(normalize=True).round(2).to_dict())
    print("behind sided rows", d.loc[d["side"] != 0, "kind"].value_counts(normalize=True).round(2).to_dict())
    kinds = {"all": None, "positions opened": ("new longs", "new shorts"), "closed": ("shorts closing", "longs closing"),
             "steady": (bl.STEADY,)}
    for h in ("f1", "f2", "f5"):
        x = d[h] - d.groupby("day")[h].transform("mean")
        for name, ks in kinds.items():
            m = d["side"] != 0 if ks is None else d["kind"].isin(ks)
            s = (x[m & (d["side"] == 1)].groupby(d["day"]).mean() - x[m & (d["side"] == -1)].groupby(d["day"]).mean()).dropna()
            s = s.iloc[::2] if h == "f5" else s
            n = len(s) // 2
            print(f"A {h} {name:17s} LONG-SHORT {s.mean() * 1e4:+6.1f}bp t {t(s):+.2f} halves {t(s.iloc[:n]):+.2f} / "
                  f"{t(s.iloc[n:]):+.2f} ({len(s)} dates); went its way {(np.sign(d[h][m]) == d['side'][m]).mean():.1%}")
    e = d[d["held"].notna() & d["p"].notna()]
    b = np.digitize(e["p"], [.35, .5, .65, .8])
    print(f"B AUC {auc(e['p'].to_numpy(), e['held'].to_numpy()):.3f}, {len(e):,} rows; said->held",
          [(round(e["p"][b == i].mean(), 2), round(e["held"][b == i].mean(), 2), int((b == i).sum())) for i in range(5)])
    print("  by year", {y: round(auc(g["p"].to_numpy(), g["held"].to_numpy()), 2) for y, g in e.groupby(e["day"].dt.year)})


if __name__ == "__main__":
    main()
