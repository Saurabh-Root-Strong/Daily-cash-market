"""
Weekly trend study: once a player starts giving back a multi-week position,
(a) does the turn go all the way, more often than luck, and (b) does Nifty follow?

    python scripts/study_player_weekly.py

(a) One event per move: the first week-end a stage shows. "All the way" = the whole move is undone before the
position makes a new extreme. Chance = the same count after shuffling the player's weekly changes.
(b) Nifty from the NEXT open (the file publishes after the close) against every week since 2018.
Overlapping horizons and few events: read |t| under 3 as nothing, given how many cells are printed.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analytics import player_weekly as pw                       # noqa: E402
from src.analytics.big_players import _load                         # noqa: E402
from src.analytics.player_stance import build                       # noqa: E402

HORIZONS = (5, 10, 20, 40)


def shuffled(v: np.ndarray, n: int = 150) -> dict:
    """The same count on the player's own weekly changes in random order: what chance alone gives."""
    rng, d = np.random.default_rng(0), np.diff(v)
    out = {k: [] for k in pw.CHANCE}
    for _ in range(n):
        x = np.r_[v[0], v[0] + np.cumsum(rng.permutation(d))]
        t = pw.anchored_frame(pd.Series(x))
        for k in out:
            out[k].append((pw.odds(x, t, k) or (0, np.nan))[1])
    return out


def main(as_of=date(2026, 12, 24)):
    wide, px, exp = _load(as_of)
    fr = build(wide, exp)
    o, c = px["open_val"].to_numpy(), px["close_val"].to_numpy()
    at = {d: i for i, d in enumerate(px.index)}

    def fwd(d, h):
        i = at[d]
        return 100 * (c[i + h] / o[i + 1] - 1) if i + h < len(c) else np.nan

    cells = []
    for p in ("FII", "Pro", "Client"):
        for book, s in pw._levels(wide, fr, p).items():
            s = s.dropna()
            w = s.reindex(pw.week_ends(s.index))
            t, v = pw.anchored_frame(w), w.to_numpy()
            null = shuffled(v)
            weeks = w.index[t["stage"] != "no data"]
            for stage in pw.CHANCE:
                n, pct = pw.odds(v, t, stage)
                x = np.array(null[stage])
                print(f"{p} {book} {stage}: {n} finished, all the way {pct:.0f}%, chance {np.nanmean(x):.0f}%, "
                      f"p {np.nanmean(x >= pct):.2f}")
                for side, name in ((-1, "bearish"), (1, "bullish")):
                    ev = [i for i in pw.events(t, stage) if t["side"].iloc[i] == side]
                    line = f"   {name} {stage:9} n {len(ev):2} |"
                    for h in HORIZONS:
                        base = np.array([fwd(d, h) for d in weeks])
                        base = base[np.isfinite(base)]
                        x = np.array([fwd(w.index[i], h) for i in ev])
                        x = x[np.isfinite(x)]
                        tt = -side * (x.mean() - base.mean()) / (x.std(ddof=1) / np.sqrt(len(x)))
                        cells.append(tt)
                        line += f" {h}d up {100 * (x > 0).mean():.0f}/{100 * (base > 0).mean():.0f} {x.mean():+.1f}/{base.mean():+.1f} t{tt:+.1f} |"
                    print(line)
            if p == "FII":
                print(f"   {book}: weekly change vs own last week {w.diff().rank().corr(w.diff().shift().rank()):+.2f}, "
                      f"stages {t['stage'].value_counts().to_dict()}")
    print(f"{len(cells)} Nifty cells, best t {max(cells):+.1f}, worst {min(cells):+.1f}")


if __name__ == "__main__":
    main()
