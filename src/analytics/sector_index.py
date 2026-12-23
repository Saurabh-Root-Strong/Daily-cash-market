"""
F&O sectors — NSE's sector indices read through their members' STOCK futures.

No sector index has futures of its own (NSE lists index F&O only on Nifty, Bank Nifty, Fin Nifty, Midcap
Select, Next 50). So a sector here is a BASKET: the index's heaviest members that have stock futures that
day, read with the same bucket rule as the Index Performance tables (index_stance.bucket_board).

MEMBERS AND WEIGHTS: NSE's constituents feed (index_weights.fetch_live, `weightage`, sums to 100), one file a
day per sector, saved by the nightly refresh. The basket on a session:
  1. the nearest weights file at or before it (the earliest file, applied BACKWARDS, before the first:
     `backfilled` -- a reader then may have seen other members; the page says so);
  2. keep only members with a near-month stock future THAT session (the stance panel's near rows start at a
     stock's F&O listing, so this is point-in-time);
  3. ALL of those (TOP_N=None; an int would cap it), cut into Top / Next / Rest on the widest weight gaps (each bucket >= 2
     names: one stock is a stock, not a bucket), plus 'All k' at equal weight.
A sector with under MIN_FNO F&O members is not read (Nifty Media had none on 22 Dec 2026).

WHAT IT IS NOT: the stance is the equal-weight basket's, not the cap-weighted index's. Nifty IT is 30% INFY;
the basket gives INFY 1/10. The 'Weight covered' figure says how much of the index its F&O members are.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

# code (file-name safe) -> (NSE feed name, display name). Order = the page's order.
SECTORS = {
    "S_IT": ("NIFTY IT", "Nifty IT"),
    "S_PVTBANK": ("NIFTY PVT BANK", "Nifty Private Bank"),
    "S_PSUBANK": ("NIFTY PSU BANK", "Nifty PSU Bank"),
    "S_AUTO": ("NIFTY AUTO", "Nifty Auto"),
    "S_PHARMA": ("NIFTY PHARMA", "Nifty Pharma"),
    "S_HEALTH": ("NIFTY HEALTHCARE", "Nifty Healthcare"),
    "S_FMCG": ("NIFTY FMCG", "Nifty FMCG"),
    "S_METAL": ("NIFTY METAL", "Nifty Metal"),
    "S_REALTY": ("NIFTY REALTY", "Nifty Realty"),
    "S_ENERGY": ("NIFTY ENERGY", "Nifty Energy"),
    "S_OILGAS": ("NIFTY OIL AND GAS", "Nifty Oil & Gas"),
    "S_INFRA": ("NIFTY INFRA", "Nifty Infrastructure"),
    "S_CONSDUR": ("NIFTY CONSR DURBL", "Nifty Consumer Durables"),
    "S_CONSUMP": ("NIFTY CONSUMPTION", "Nifty India Consumption"),
    "S_CAPMKT": ("NIFTY CAPITAL MKT", "Nifty Capital Markets"),
    "S_DEFENCE": ("NIFTY IND DEFENCE", "Nifty India Defence"),
    "S_CHEM": ("NIFTY CHEMICALS", "Nifty Chemicals"),
    "S_CEMENT": ("NIFTY CEMENT", "Nifty Cement"),
    "S_PSE": ("NIFTY PSE", "Nifty PSE"),
    "S_CPSE": ("NIFTY CPSE", "Nifty CPSE"),
    "S_COMMOD": ("NIFTY COMMODITIES", "Nifty Commodities"),
    "S_MEDIA": ("NIFTY MEDIA", "Nifty Media"),
}
# scripts/study_sector_basket.py, 22 Dec 2026, after the audit (every F&O member, sticky cuts, All row weighted by
# NSE's weights), sessions 2023-01 .. 2026-12, TODAY's baskets applied backwards (hindsight in membership: read
# as an upper bound).
#   TRACKING: the same trend rule run on the real sector index closes (index_data): the All row's near label
#     was the index's on 90.4% of sessions, the OPPOSITE side 0.2% (equal weight: 83.4% / 0.7%). Baseline: a
#     basket against ANOTHER sector's index agrees 56%. Coverage now matters (corr +0.46): Chemicals (67%
#     covered) 71.8%, Defence (78%) 75.5%; Capital Markets (84.5%) 84.7%; every better covered sector >= 88%. THIN_COVER flags
#     it. Cement (62%) read 95.7%, but on 69 sessions only.
#   COST OF NO CAP: a bucket needs QUORUM (60%) of its members trading futures each day; a big basket whose
#     names joined F&O late reads a shorter history (Energy, 26 names: 372 sessions vs 985 with 10).
#   PRESSURE: walk-forward AUC 0.677 on 104,990 bucket readings (All .678, Top .680, Next .677, Rest .673;
#     2023-24 .668, 2025-26 .687), calibrated: near the flip .40->.43, fading .58->.56, holding .72->.69,
#     firm .87->.84. ~44 label changes a year; near == next 97.2% of sessions.
#   CUT CHURN (60 sessions of price-drifted daily weights): bucket membership changed 65 times plain, 4 sticky.
#     Weights drifted back by price to each past day instead of today's: 91.5% / 0.1%, so not an artefact of them.
#   DIRECTION: NOTHING (scripts/study_sector_direction.py, 23 Dec 2026; t by calendar month, bar 3 + both halves 2).
#     Label vs the real index's next 5 / 10 sessions: +0.08% t +0.9 / +0.14% t +0.8; LONG sectors minus SHORT
#     sectors the same day: +0.16% t +1.4 / +0.14% t +0.7. 2025-26 alone: t +0.1 / -0.6 / +1.1 / -0.2.
STUDY = {"same": 0.904, "opp": 0.002, "same_eq": 0.834, "base": 0.56, "worst": ("Nifty Chemicals", 0.718, 0.037),
         "auc": 0.677, "rows": 104990,
         "bands": {"near the flip": (0.40, 0.43), "fading": (0.58, 0.56), "holding": (0.72, 0.69),
                   "firm": (0.87, 0.84)}, "near_eq_next": 0.972}
THIN_COVER = 80.0   # weight covered under this (%): the basket tracks its index visibly worse
TOP_N = None        # every member with stock futures (user, 22 Dec 2026: no cap at 10); an int caps it
MIN_FNO = 4         # fewer F&O members than this -> the sector is not read
MIN_BUCKET = 2
# STICKY CUT (audit 22 Dec 2026): re-cutting every daily file on price-drifted weights moved the Top / Next /
# Rest boundary 4-12 times in 60 sessions in 14 of 21 sectors (Commodities 12, CPSE 9, PSU Bank 8). A bucket's
# series is rebuilt from its CURRENT members, so a re-cut rewrote its history: label, held-for and since could
# jump with no price move. Now the previous file's split is kept while it still separates the names (every
# boundary gap >= 0) and scores at least HYST of the best split's gap sum; a new member set re-cuts.
HYST = 0.5

_ROOT = Path(__file__).resolve().parents[2]
_DIR = _ROOT / "data" / "index_weights"


def is_sector(code: str) -> bool:
    return code in SECTORS


def name(code: str) -> str:
    return SECTORS[code][1] if code in SECTORS else code


def _files(code: str) -> list:
    return sorted(_DIR.glob(f"weights_{code}_2*.json"))


@lru_cache(maxsize=1)
def _renames() -> dict:
    """{old ticker: current ticker} (NSE's symbol-change list and the cash file): an older file's names in today's spelling,
    which is the spelling the stance panel files every series under."""
    try:
        from src.analytics.sector_stance import _chain, _listed_changes, _printed_changes
        a, b = _listed_changes(), _printed_changes()
        return _chain(a, b, {n for _, n in a + b})          # always today's ticker, sector master or not
    except Exception:                                                  # noqa: BLE001 - names as given
        return {}


@lru_cache(maxsize=None)     # one small dict per file; ~22 new files a session, all walked by _history
def _read(path: str, mtime: float) -> tuple:
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    ren, w = _renames(), {}
    for k, v in (j.get("w") or {}).items():
        if k and k != "None" and v is not None:
            s = ren.get(str(k), str(k))
            w[s] = w.get(s, 0.0) + float(v)
    return pd.Timestamp(j["day"]), w


def _good(code: str) -> list:
    """[(file date, weights)] oldest first, readable files only (weights sum to ~100)."""
    got = []
    for f in _files(code):
        try:
            got.append(_read(str(f), f.stat().st_mtime))
        except Exception:                                              # noqa: BLE001 - skip a bad file
            continue
    return [g for g in got if g[1] and abs(sum(g[1].values()) - 100) < 2]


def weights_file(code: str, day) -> tuple:
    """(file date, {symbol: weight}, backfilled) -- the newest file dated on or before `day`; before the
    first file, the first file (backfilled=True). (None, {}, False) when the sector has no file."""
    got = _good(code)
    day = pd.Timestamp(day).normalize()
    if not got:
        return None, {}, False
    before = [g for g in got if g[0] <= day]
    if before:
        fd, w = before[-1]
        return fd, w, False
    fd, w = got[0]
    return fd, w, True


@lru_cache(maxsize=2)
def _fno_map(stamp: str) -> tuple:
    """(sessions, [names with a near-month future that session]), one pass over the panel per F&O file:
    the sticky walk asks for every saved file's date, so a scan per date would grow with the archive."""
    from src.analytics import futures_stance as fs
    p = fs.get_panel(date.fromisoformat(stamp))
    if p is None or p.empty:
        return pd.DatetimeIndex([]), []
    near = p.loc[p["slot"] == "near", ["trade_date", "symbol"]]
    near = near.assign(symbol=near["symbol"].astype(str))
    g = near.groupby("trade_date", sort=True)["symbol"].agg(frozenset)
    return pd.DatetimeIndex(g.index), list(g)


def _fno_cached(stamp: str, day: pd.Timestamp) -> frozenset:
    days, names = _fno_map(stamp)
    i = days.searchsorted(day, side="right") - 1
    return names[i] if i >= 0 else frozenset()


_LATEST = [0.0, None]


def _latest():
    """futures_stance.latest_session() is a database read: asked once a minute at most."""
    import time
    from src.analytics import futures_stance as fs
    if time.monotonic() - _LATEST[0] > 60 or _LATEST[1] is None:
        _LATEST[:] = [time.monotonic(), fs.latest_session()]
    return _LATEST[1]


def fno_on(day) -> frozenset:
    """Stocks with a near-month future on `day` (the last session on or before it)."""
    end = _latest()
    return _fno_cached(pd.Timestamp(end).date().isoformat(), pd.Timestamp(day).normalize()) if end else frozenset()


def cut(weights: list) -> list:
    """Bucket sizes for names sorted heaviest first, cut on the widest weight gaps.

    n >= 6: two cuts (Top / Next / Rest), the pair of gaps with the largest sum, each bucket >= 2 names.
    n 4-5: one cut (Top / Rest) on the widest gap. Ties go to the higher cut."""
    n = len(weights)
    if n < 2 * MIN_BUCKET:
        return [n]
    gap = {k: weights[k - 1] - weights[k] for k in range(1, n)}       # cut before index k = top k names
    if n < 3 * MIN_BUCKET:
        a = max(range(MIN_BUCKET, n - MIN_BUCKET + 1), key=lambda k: (gap[k], -k))
        return [a, n - a]
    best = None
    for a in range(MIN_BUCKET, n - 2 * MIN_BUCKET + 1):
        for b in range(a + MIN_BUCKET, n - MIN_BUCKET + 1):
            s = (gap[a] + gap[b], -a, -b)
            if best is None or s > best[0]:
                best = (s, a, b)
    _, a, b = best
    return [a, b - a, n - b]


def best_split(ranked: list) -> tuple:
    """(parts, score) for [(symbol, weight)] heaviest first: parts = tuple of name tuples (Top, Next, Rest)."""
    w = [v for _, v in ranked]
    sizes = cut(w)
    parts, i = [], 0
    for k in sizes:
        parts.append(tuple(s for s, _ in ranked[i:i + k]))
        i += k
    return tuple(parts), score(dict(ranked), tuple(parts))


def score(w: dict, parts: tuple) -> float | None:
    """Sum of the weight gaps at a split's boundaries; None when a boundary no longer separates the names
    (a lower bucket's heaviest outweighs an upper bucket's lightest) or a name has no weight."""
    if any(s not in w for p in parts for s in p):
        return None
    tot = 0.0
    for up, lo in zip(parts, parts[1:]):
        g = min(w[s] for s in up) - max(w[s] for s in lo)
        if g < 0:
            return None
        tot += g
    return tot


def sticky(prev: tuple | None, ranked: list) -> tuple:
    """Keep `prev` (parts) when it covers the same names, still separates them and scores >= HYST x the best
    split; else the best split. ranked = [(symbol, weight)] heaviest first."""
    best, bs = best_split(ranked)
    if prev and {s for p in prev for s in p} == {s for s, _ in ranked} and all(len(p) >= MIN_BUCKET for p in prev):
        sc = score(dict(ranked), prev)
        if sc is not None and sc >= HYST * bs:
            return prev
    return best


@lru_cache(maxsize=64)
def _history(code: str, stamp: tuple) -> dict:
    """{file date: parts}, walked oldest file first with the sticky rule (F&O names as of each file)."""
    out, prev = {}, None
    for fd, w in _good(code):
        ranked = [(s, v) for s, v in sorted(w.items(), key=lambda x: -x[1]) if s in fno_on(fd)]
        if len(ranked) < MIN_FNO:
            prev = None
            continue
        prev = sticky(prev, ranked)
        out[fd] = prev
    return out


def _parts(code: str, fd, ranked: list) -> tuple:
    """The split on a session whose newest file is fd: that file's sticky split when the session's F&O
    names are the same, else (a name joined / left F&O since, or a back date) the sticky rule from it."""
    stamp = tuple((f.name, f.stat().st_mtime) for f in _files(code)) + (str(_latest()),)
    prev = _history(code, stamp).get(fd)
    return sticky(prev, ranked)


def meta(code: str, day) -> dict:
    """The sector basket on `day`, in index_largecap.index_meta's shape: buckets, source, effective, plus
    weights / coverage / what was left out. {} for an unknown code; 'error' set when it cannot be read."""
    if code not in SECTORS:
        return {}
    fd, w, back = weights_file(code, day)
    out = {"effective": fd, "provisional": back, "backfilled": back, "n_index": len(w),
           "source": (f"NSE constituents feed ({SECTORS[code][0]}), file {fd:%d %b %Y}" if fd is not None
                      else "no NSE weights file yet")}
    if not w:
        return {**out, "buckets": {}, "error": "no NSE weights file for this sector yet (the nightly update saves one)"}
    fno = fno_on(day)
    ranked = sorted(w.items(), key=lambda x: -x[1])
    have = [(s, v) for s, v in ranked if s in fno]
    top = have[:TOP_N] if TOP_N else have
    out.update(n_fno=len(have), weights={s: v for s, v in top},
               coverage=float(sum(v for _, v in top)),
               missing_heavy=[s for s, v in ranked if s not in fno],          # heaviest first
               missing_w={s: v for s, v in ranked if s not in fno})
    if len(top) < MIN_FNO:
        return {**out, "buckets": {}, "error": f"only {len(top)} of its {len(w)} stocks have futures (needs {MIN_FNO})"}
    parts = _parts(code, fd, top)
    labels = (["Top", "Next", "Rest"] if len(parts) == 3 else ["Top", "Rest"] if len(parts) == 2 else ["All"])
    b = {}
    for lab, p in zip(labels, parts):
        b[f"{lab} {len(p)}"] = tuple(sorted(p, key=lambda s: -out["weights"][s]))
    alln = f"All {len(top)}"
    if len(parts) > 1:
        b[alln] = tuple(s for s, _ in top)
    out["buckets"] = b
    # the All row stands for the sector INDEX: weighted by NSE's own weights (audit 22 Dec 2026: tracks the
    # real index's label 89.5% of sessions vs 83.4% at equal weight). Top / Next / Rest stay equal weight,
    # like the Nifty tabs' buckets.
    out["cap"] = {alln: dict(out["weights"])}
    out["split_score"] = score(out["weights"], parts) if len(parts) > 1 else None
    return out


def all_label(m: dict) -> str | None:
    """The 'All k' bucket's name in a meta dict (NSE-weighted for a sector)."""
    return next((k for k in (m.get("buckets") or {}) if k.startswith("All")), None)


def first_file(code: str) -> date | None:
    f = _files(code)
    if not f:
        return None
    try:
        return _read(str(f[0]), f[0].stat().st_mtime)[0].date()
    except Exception:                                                  # noqa: BLE001
        return None
