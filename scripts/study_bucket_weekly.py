"""
Do the bucket week rows (bucket_weekly.py) say anything about the next 1, 2 or 4 weeks? 4 indices, Top / Next / Rest,
July 2022 - 24 Dec 2026, each bucket against its own average. t: one number per week (buckets share the market),
corrected for overlapping weeks. Members before 31 Mar 2026 are a later list, which can only flatter the numbers.

Result, 31 Dec 2026, weeks from expiry to expiry: 24 tests, best |t| 1.2, signs differ between halves. The side is the same a week later 75% of the time.
"""
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.disable(50)

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from src.analytics import bucket_weekly as bw           # noqa: E402
from src.analytics import futures_stance as fs          # noqa: E402
from src.analytics import index_stance as xs            # noqa: E402

DAY = date(2026, 12, 24)
CELLS = {"LONG": lambda f: f.st == "long", "SHORT": lambda f: f.st == "short", "FLAT": lambda f: f.st == "flat",
         "turned LONG": lambda f: (f.st == "long") & (f.prev != "long"),
         "turned SHORT": lambda f: (f.st == "short") & (f.prev != "short"),
         "LONG but week down": lambda f: (f.st == "long") & (f.ret < 0),
         "SHORT but week up": lambda f: (f.st == "short") & (f.ret > 0),
         "near and next differ": lambda f: (f.st != f.nx) & f.nx.isin(["long", "short", "flat"])}


def rows() -> pd.DataFrame:
    p, c = fs.get_panel(), fs.get_cash()
    wk = bw.sessions(p, DAY, 234)[::-1]
    ends, days, out = [w[-1] for w in wk], [d for w in wk for d in w], []
    for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        for b in [b for b in xs.basket(DAY, sym)["buckets"] if not b.startswith("All")]:
            said = {}
            for mem, w, ds in bw._same_basket(ends, sym, b, "size"):
                pp, cc = bw._cut(p, c, mem)
                near, nxt = (xs.bucket_series(pp, mem, s, b, w, cc).set_index("trade_date")["stance"] for s in xs.SLOTS)
                said |= {d: (near[pd.Timestamp(d)], nxt.get(pd.Timestamp(d))) for d in ds if pd.Timestamp(d) in near.index}
            r, _ = bw.moves(p, c, days, sym, b)
            wr = [bw.total([r[d] for d in w]) for w in wk]
            for i, d in enumerate(ends):
                ahead = [bw.total(wr[i + 1:i + 1 + h]) if i + h < len(wk) else np.nan for h in (1, 2, 4)]
                if d in said:
                    out.append((sym, b, i, *said[d], wr[i], *ahead))
    f = pd.DataFrame(out, columns="sym b i st nx ret f1 f2 f4".split())
    f = f[f.st.isin(["long", "short", "flat"])]
    f["prev"] = f.groupby(["sym", "b"]).st.shift()
    for h in (1, 2, 4):
        f[f"x{h}"] = 100 * (f[f"f{h}"].astype(float) - f.groupby(["sym", "b"])[f"f{h}"].transform("mean").astype(float))
    return f


def t_stat(x: pd.Series, h: int) -> float:
    e = x.to_numpy() - x.mean()
    v = e @ e + sum(2 * (1 - k / h) * (e[k:] @ e[:-k]) for k in range(1, h))
    return x.mean() * len(x) / np.sqrt(v)


if __name__ == "__main__":
    f = rows()
    for name, cell in CELLS.items():
        x, got = f[cell(f)], []
        for h in (1, 2, 4):
            a, b = (x[(x.i < f.i.median()) == k][f"x{h}"].mean() for k in (True, False))
            got.append(f"{h}w {x[f'x{h}'].mean():+.2f}% t {t_stat(x.groupby('i')[f'x{h}'].mean().dropna(), h):+.1f} ({a:+.2f} / {b:+.2f})")
        print(f"{name:21}{len(x):5}  " + " | ".join(got))
    nx = f.groupby(["sym", "b"]).st.shift(-1)
    side = f.st.isin(["long", "short"]) & nx.notna()
    print(f"same side a week later: {(nx == f.st)[side].mean():.0%}")
