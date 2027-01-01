"""
Sector stance board: the Commodity Market stance table, rebuilt for the 24 canonical NSE sectors.

One row per sector. The RULE is the commodity board's (21-session move, z-scored against its own
trailing year, quarter-sigma dead band). The evidence is NOT borrowed: every number this module
quotes was re-measured on the NSE cash file 2018-2026 by scripts/study_sector_stance.py, and the
constants below are that study's output.

A sector has no futures contract, no open interest and no exchange price of its own, so the
price is BUILT from its stocks. Traps that walks into, each handled here:

1. CORPORATE ACTIONS. `daily_data.prev_close` is raw: a 1:1 bonus is a -50% "crash" in that stock
   and a dent in its whole sector. Returns come from `adjusted_returns.ret_sql`, the one allowed
   definition; anything still beyond MAX_RET that also OPENED that far off is a change of units.
2. ONE STOCK IS NOT A SECTOR. Weighting by turnover makes Telecom = BHARTIARTL (up to 48% of the
   sector's rupees) and the sector's verdict that stock's shadow. Each stock's weight is capped at
   W_CAP of the sector and the excess is shared out over the rest (water-filling); a basket too
   small to respect the cap (under 1/W_CAP names) is equal weight.
3. TODAY'S TURNOVER IS NOT A WEIGHT. A block deal or a result-day spike would put a stock's own
   news into the sector's move the day it happens. The weight is the stock's median turnover over
   the 21 sessions BEFORE today, or over the year before it where that is smaller: a small company in
   a burst of trading had taken over its sector (CUPID, Dec 2026: 17% of FMCG, more than ITC, and two
   thirds of its fall). Against NSE's own sector indices the same label then shows 79% of days since
   mid-2022 instead of 77%, better in 11 of 12 sectors.
4. ILLIQUID NAMES. Under LIQ_MIN (Rs Cr/day, trailing median) a stock's close is a handful of
   trades: it does not vote in the move. It still counts in the sector's traded value.
5. A STOCK BACK AFTER A GAP (suspension, a spell in BE / trade-for-trade). Its first return books
   the whole gap in one session; that return is dropped. After more than GAP_NEW missing sessions its
   turnover from before the gap is dropped too (MTARTECH, Oct 2026: 20% of Capital Goods on Rs 1,146
   Cr/day while it traded 100): it counts again once W_MIN new sessions are on record, as a listing does.
6. RENAMES. The cash file keeps the name of the day (ZOMATO -> ETERNAL, LTI -> LTIM -> LTM), the
   sector master holds today's name: NSE's symbol-change list plus the renames the cash file itself
   shows (`_printed_changes`) chain old to new, or the old name falls out of its sector for the years
   before the rename.
7. MEMBERSHIP IS TODAY'S. The canonical taxonomy is a current map applied to the past: a company
   that delisted or merged before it was mapped is not in its sector's history, except the four that
   had futures (config/merged_companies.csv: HDFC, IDFC, MINDTREE, PEL). That is a survivor tilt in the history; the study measures
   how much of each year's turnover the map covers (80% in 2018, 95% in 2026).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics.options_board import ADJ_JUMP
from src.data.repository import query_dataframe

MOM_N = 21              # the move the stance is read on, in sessions
MOM_MIN = 15            # fewest returns a window may hold and still be called a 21-session move
Z_WIN, Z_MIN = 252, 126
DEAD = 0.25             # |z| under this = FLAT
WARMUP = MOM_MIN + Z_MIN
W_WIN, W_MIN = 21, 5    # trailing sessions behind a stock's weight
W_YEAR = 252            # ... and the longer look a burst of trading is held to: the smaller of the two counts
GAP_NEW = 10            # missing more sessions than this, a stock starts its turnover record again
W_CAP = 0.20            # most of a sector one stock may carry
LIQ_MIN = 1.0           # Rs Cr/day (trailing median): under it a stock does not vote in the move
MAX_RET = 0.35          # an adjusted close-to-close beyond this must have opened inside ADJ_JUMP to be a move
MIN_NAMES = 5           # fewer voting stocks than this = a thin basket
PRESS_H = 10
PRESS_MIN_FIT = 2000
PRESS_YEARS = 2         # the fit learns from the last two years only, see PRESSURE below
RANK_N, RANK_MIN = 120, 40
EXCLUDE = ("ETF", "Others")
BENCH = "Nifty 500"

STANCE_CHIP = {"long": "▲ LONG", "short": "▼ SHORT", "flat": "■ FLAT", "no data": "—"}
REL_CHIP = {"long": "leading", "short": "lagging", "flat": "in line", "no data": "—"}


_CHANGES_FILE = Path(__file__).resolve().parents[2] / "config" / "symbol_changes.csv"
_MERGED_FILE = _CHANGES_FILE.with_name("merged_companies.csv")


def _file_crc(f: Path) -> int:
    import zlib
    try:
        return zlib.crc32(f.read_bytes()) % 1000000
    except OSError:
        return 0


# ── stock-level file ─────────────────────────────────────────────────────────────────────────
def _listed_changes() -> list:
    """[(old, new)] of NSE's symbol-change list, oldest first."""
    try:
        sc = pd.read_csv(_CHANGES_FILE)
    except Exception:                                                  # noqa: BLE001
        return []
    sc = sc.sort_values("changed_on") if "changed_on" in sc else sc
    return list(zip(sc["old_symbol"].astype(str), sc["new_symbol"].astype(str)))


def _printed_changes() -> list:
    """[(old, new)] the cash file itself shows: the new ticker's first session is the one right after the
    old ticker's last, and its printed PREVIOUS close is the old one's last close to the paisa. The list
    in config is a dated copy (ICICIPRULI -> ICICILIFE, 23 Oct 2026, is not in it). Over 2018-2026 this
    finds 301 pairs; every one is a rename, 39 of them missing from the list."""
    x = query_dataframe(
        """WITH e AS (SELECT symbol, trade_date d, close_price c, prev_close p FROM daily_data WHERE series = 'EQ'),
                cal AS (SELECT d, LEAD(d) OVER (ORDER BY d) nx FROM (SELECT DISTINCT d FROM e)),
                z AS (SELECT symbol, MIN(d) a, MAX(d) b FROM e GROUP BY 1)
           SELECT o.symbol AS old_symbol, n.symbol AS new_symbol
           FROM z o JOIN cal ON cal.d = o.b JOIN z n ON n.a = cal.nx
                JOIN e eo ON eo.symbol = o.symbol AND eo.d = o.b
                JOIN e en ON en.symbol = n.symbol AND en.d = n.a
           WHERE eo.c > 0 AND en.p = eo.c""", [])
    if x.empty:
        return []
    # two candidates for one name on one day (equal prices): not evidence of either
    x = x[~x["old_symbol"].duplicated(keep=False) & ~x["new_symbol"].duplicated(keep=False)]
    return list(zip(x["old_symbol"].astype(str), x["new_symbol"].astype(str)))


def _chain(listed: list, printed: list, known) -> dict:
    """{ticker: the name its company is filed under}, chains followed. That is today's ticker, unless the
    sector master (`known`) still holds only an older one: then the whole company stays under that name
    (MAHSCOOTER -> BAJAJNIV) instead of leaving its sector on the day it is renamed."""
    names = {}
    for o, n in listed:
        if o != n:
            names[o] = n
    for o, n in printed:
        if o != n and o not in names:
            names[o] = n
    step = dict(names)
    for o in step:
        seen, n = {o}, step[o]
        while n in step and step[n] not in seen and n not in seen:
            seen.add(n)
            n = step[n]
        names[o] = n
    olds: dict = {}
    for o, n in names.items():
        olds.setdefault(n, []).append(o)
    for n, os_ in olds.items():
        home = next((o for o in reversed(os_) if o in known), None)
        if n not in known and home is not None:
            names.update({o: home for o in os_ if o != home})
            names.pop(home, None)
            names[n] = home
    return names


_NAMES_MEM: dict = {}


def _names() -> dict:
    """{ticker: name its company is filed under} from NSE's list and the cash file (`_chain`)."""
    q = query_dataframe("SELECT COUNT(*) n, MAX(trade_date) d FROM daily_data WHERE series = 'EQ'", [])
    smap = _sector_map()
    key = (tuple(str(x) for x in q.iloc[0]) if len(q) else (), _file_crc(_CHANGES_FILE), hash(frozenset(smap)))
    if key not in _NAMES_MEM:
        got = _chain(_listed_changes(), _printed_changes(), set(smap))
        _NAMES_MEM.clear()
        _NAMES_MEM[key] = got
    return _NAMES_MEM[key]


def _merged() -> dict:
    """{merged F&O company: the listed peer whose sector and subsector it takes} (config/merged_companies.csv)."""
    try:
        m = pd.read_csv(_MERGED_FILE, comment="#", dtype=str)
        return dict(zip(m["symbol"].str.strip(), m["like"].str.strip()))
    except (OSError, ValueError, KeyError):
        return {}


def _with_merged(m: dict) -> dict:
    return {**{s: m[p] for s, p in _merged().items() if p in m}, **m}


def _sector_map() -> dict:
    m = query_dataframe("SELECT symbol, sector FROM v_sector_master WHERE sector IS NOT NULL", [])
    return _with_merged({s: x for s, x in zip(m["symbol"].astype(str), m["sector"].astype(str)) if x not in EXCLUDE})


SEP = " › "             # sector › subsector, the subsector panel's group key
UNCLASSIFIED = "Unclassified"


def _sub_map() -> dict:
    """{symbol: subsector}. The subsector is the researched business SEGMENT where one exists
    (config/stock_segments.csv: Pharma -> API, CDMO / CRDMO, US generics ...; auto components;
    civil construction; specialty chemicals), else NSE's basic industry (v_sector_master.industry).
    NSE's own deepest level lumps 92 pharma companies into one 'Pharmaceuticals' bucket."""
    try:
        m = query_dataframe(
            """SELECT v.symbol, COALESCE(NULLIF(TRIM(g.segment), ''), NULLIF(TRIM(v.industry), '')) sub
               FROM v_sector_master v
               LEFT JOIN (SELECT symbol, ANY_VALUE(segment) segment FROM stock_segments GROUP BY 1) g
                 USING (symbol)""", [])
    except Exception:                                                  # noqa: BLE001 - no segment table
        m = query_dataframe("SELECT symbol, industry sub FROM v_sector_master", [])
    return _with_merged({s: (x if isinstance(x, str) and x else UNCLASSIFIED)
                         for s, x in zip(m["symbol"].astype(str), m["sub"])})


_MERGE_FILE = Path(__file__).resolve().parents[2] / "config" / "subsector_merge.csv"


def _sub_merge() -> dict:
    """{(sector, subsector): subsector} from config/subsector_merge.csv: an NSE basic industry that
    names the same business as a hand-assigned segment beside it joins that segment's row."""
    try:
        m = pd.read_csv(_MERGE_FILE, comment="#", dtype=str).dropna(subset=["sector", "from_sub", "to_sub"])
    except (OSError, ValueError, KeyError):
        return {}
    return {(a.strip(), b.strip()): c.strip() for a, b, c in zip(m["sector"], m["from_sub"], m["to_sub"])}


def _raw(end) -> pd.DataFrame:
    from src.analytics.adjusted_returns import open_gap_sql, ret_sql
    r = query_dataframe(
        f"""SELECT b.symbol, b.trade_date, {ret_sql('b')} / 100.0 r, b.turnover_lacs / 100.0 turn,
                   b.deliv_per, {open_gap_sql('b')} gap
            FROM daily_data b WHERE b.series = 'EQ' AND b.trade_date <= ?""", [end])
    if r.empty:
        return r
    r["trade_date"] = pd.to_datetime(r["trade_date"]).astype("datetime64[ns]")
    for c in ("r", "turn", "deliv_per", "gap"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    return r


def build_stocks(end) -> pd.DataFrame:
    """One row per stock x session of every stock mapped to a real sector.

    Columns: symbol, sector, sub (subsector), trade_date, i (session number), r (adjusted return,
    NaN where it cannot be read), turn (Rs Cr), deliv_per, w0 (trailing median turnover), wb (w0, or the
    year's median where smaller: what the weights are made of), vote
    (stock counts in its group's move today), w / w_sub (capped weight inside its sector / its
    subsector today, 0 if not voting), mom21 (the stock's own 21-session move)."""
    r = _raw(end)
    if r.empty:
        return r
    cal = np.array(sorted(r["trade_date"].unique()), dtype="datetime64[ns]")
    pos = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    names = _names()
    smap = _sector_map()
    sub = _sub_map()
    old = r["symbol"].astype(str)
    new = old.map(lambda s: names.get(s, s))
    # today's name if the master knows it, else the name of the day (a few masters hold the old one)
    sec = new.map(smap)
    sec = sec.fillna(old.map(smap))
    r["symbol"] = np.where(new.map(smap).notna(), new, old)
    r["sector"] = sec
    r = r[r["sector"].notna()].copy()
    r["sub"] = r["symbol"].map(sub).fillna(UNCLASSIFIED)
    mg = _sub_merge()
    if mg:
        r["sub"] = [mg.get((a, b), b) for a, b in zip(r["sector"].astype(str), r["sub"])]
    # a renamed company traded under both names on one day (rare): keep the larger book
    r = r.sort_values(["symbol", "trade_date", "turn"]).drop_duplicates(["symbol", "trade_date"], keep="last")
    r["i"] = r["trade_date"].map(pos).astype(int)
    r = r.sort_values(["symbol", "i"]).reset_index(drop=True)
    g = r.groupby("symbol", sort=False)
    gap = g["i"].diff() != 1                         # first row, or back after missing sessions
    r.loc[gap, "r"] = np.nan
    # beyond MAX_RET: a change of units already OPENS there (PHILIPCARB's split -80%, M&M Financial's rights
    # -41%); a real fall or rise opens inside its price band and trades there (POLICYBZR 24 Sep 2026: open
    # -10%, close -36%; Yes Bank 6 Mar 2020: -10%, -56%) and is kept
    r.loc[(r["r"].abs() >= MAX_RET) & ~(r["gap"].abs() <= ADJ_JUMP), "r"] = np.nan
    r = r.drop(columns="gap")
    g = r.groupby("symbol", sort=False)
    # weight: median turnover over the W_WIN sessions BEFORE today, held to the year's; a long gap starts both again
    own = [r["symbol"], (g["i"].diff() > GAP_NEW + 1).groupby(r["symbol"], sort=False).cumsum()]
    prev = r["turn"].groupby(own, sort=False).shift()
    r["w0"] = _roll(prev, own, W_WIN, W_MIN, "median")
    r["wb"] = np.minimum(r["w0"], _roll(prev, own, W_YEAR, W_MIN, "median"))
    r["vote"] = r["r"].notna() & (r["w0"] >= LIQ_MIN)
    r["w"] = _cap_weights(r, col="wb")
    r["w_sub"] = _cap_weights(r, ("sector", "sub"), "wb")
    r["mom21"] = _roll(r["r"], own, MOM_N, MOM_MIN, "sum")
    return r


def _cap_weights(r: pd.DataFrame, by=("sector",), col: str = "w0") -> pd.Series:
    """Inside each group-session, weights proportional to `col`, none above W_CAP (water-filling).
    A basket of n voting stocks cannot respect a cap under 1/n: there it is equal weight."""
    w = r[col].where(r["vote"], 0.0).fillna(0.0).to_numpy(dtype="float64")
    key = r["i"].astype(str)
    for c in by:
        key = key + "|" + r[c].astype(str)
    codes = pd.factorize(key)[0]
    n = np.bincount(codes, weights=(w > 0).astype(float))
    cap = np.maximum(W_CAP, 1.0 / np.maximum(n, 1.0))[codes] * (1 + 1e-9)
    for _ in range(12):
        tot = np.bincount(codes, weights=w)[codes]
        w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 0.0)
        over = w > cap
        if not over.any():
            break
        excess = np.bincount(codes, weights=np.where(over, w - cap, 0.0))[codes]
        w = np.where(over, cap, w)
        free = np.bincount(codes, weights=np.where(over | (w >= cap), 0.0, w))[codes]
        w = np.where(over | (w >= cap), w, w + excess * w / np.where(free > 0, free, 1.0))
    return pd.Series(w, index=r.index)


def _bench(start, end) -> pd.Series:
    b = query_dataframe("""SELECT trade_date, close_val FROM index_data WHERE index_name = ?
                           AND trade_date >= ? AND trade_date <= ? ORDER BY trade_date""", [BENCH, start, end])
    if b.empty:
        return pd.Series(dtype="float64")
    b["trade_date"] = pd.to_datetime(b["trade_date"]).astype("datetime64[ns]")
    return b.drop_duplicates("trade_date", keep="last").set_index("trade_date")["close_val"].astype("float64")


def _group_key(s: pd.DataFrame, level: str) -> pd.Series:
    if level == "sector":
        return s["sector"].astype(str)
    return s["sector"].astype(str) + SEP + s["sub"].astype(str)


# ── sector / subsector panel ─────────────────────────────────────────────────────────────────
def build_panel(stocks: pd.DataFrame, level: str = "sector", parent: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per group x session, every reading causal (trailing windows only).

    level 'sector': a group is a sector, its benchmark the Nifty 500.
    level 'sub':    a group is 'sector › subsector' (column `sector` holds that key, `parent` and
                    `name` its two halves), its benchmark is its OWN SECTOR's return from `parent`
                    (the sector panel) -- 'vs sector' answers which subsector leads its sector.

    ret1 (capped-weight return), n (voting stocks), turn (Rs Cr, every mapped stock), deliv
    (delivery share of turnover), adv (share of voting stocks up today), breadth (share of voting
    stocks whose own 21-session move is up), top_w (largest weight), mkt (benchmark return), and
    the derived stance / relative stance / flags (see `_derive`)."""
    s = stocks
    if s.empty:
        return pd.DataFrame()
    wcol = "w" if level == "sector" else "w_sub"
    s = s.assign(grp=_group_key(s, level))
    v = s[s["vote"]]
    k = [v["grp"], v["i"]]
    wr = (v[wcol] * v["r"]).groupby(k).sum()
    n = v.groupby(k).size()
    adv = (v["r"] > 0).groupby(k).mean()
    vb = v[v["mom21"].notna()]
    br = (vb["mom21"] > 0).groupby([vb["grp"], vb["i"]]).mean()
    top = v.groupby(k)[wcol].max()
    dv = s["turn"] * s["deliv_per"].clip(0, 100) / 100.0
    tt = s.groupby([s["grp"], s["i"]])["turn"].sum()
    dd = dv.groupby([s["grp"], s["i"]]).sum(min_count=1)
    cal = s.drop_duplicates("i").set_index("i")["trade_date"].sort_index()
    secs = sorted(s["grp"].unique())
    idx = pd.MultiIndex.from_product([secs, cal.index], names=["sector", "i"])
    a = pd.DataFrame(index=idx)
    a["ret1"] = wr.reindex(idx)
    a["n"] = n.reindex(idx).fillna(0).astype(int)
    a.loc[a["n"] == 0, "ret1"] = np.nan
    a["adv"] = adv.reindex(idx)
    a["breadth"] = br.reindex(idx)
    a["top_w"] = top.reindex(idx)
    a["turn"] = tt.reindex(idx).fillna(0.0)
    a["deliv"] = (dd.reindex(idx) / tt.reindex(idx)).where(a["turn"] > 0)
    a = a.reset_index()
    a["trade_date"] = a["i"].map(cal)
    if level == "sector":
        # the benchmark on the same sessions: close over the previous session's close in OUR calendar
        b = _bench(cal.iloc[0].date(), cal.iloc[-1].date()).reindex(pd.DatetimeIndex(cal.values))
        mk = (b / b.shift() - 1.0)
        a["mkt"] = a["trade_date"].map(pd.Series(mk.values, index=cal.values))
    else:
        sp = a["sector"].str.split(SEP, n=1, regex=False)
        a["parent"], a["name"] = sp.str[0], sp.str[1]
        pr = parent.set_index(["sector", "i"])["ret1"] if parent is not None and len(parent) else None
        a["mkt"] = (pr.reindex(pd.MultiIndex.from_arrays([a["parent"], a["i"]])).to_numpy()
                    if pr is not None else np.nan)
    return _derive(a.sort_values(["sector", "i"]).reset_index(drop=True))


def _roll(s: pd.Series, keys: list, win: int, minp: int, how: str) -> pd.Series:
    """Grouped rolling statistic, aligned to `s`."""
    r = getattr(s.groupby(keys, sort=False).rolling(win, min_periods=minp), how)()
    return r.reset_index(level=list(range(len(keys))), drop=True).reindex(s.index)


def _zg(s: pd.Series, keys: list) -> pd.Series:
    m = _roll(s, keys, Z_WIN, Z_MIN, "mean")
    sd = _roll(s, keys, Z_WIN, Z_MIN, "std")
    return (s - m) / sd.replace(0, np.nan)


def _trail_z(s: pd.Series, keys: list) -> pd.Series:
    """Against the trailing 252 sessions BEFORE today (today is not its own baseline)."""
    p = s.groupby(keys, sort=False).shift()
    m = _roll(p, keys, 252, 120, "mean")
    sd = _roll(p, keys, 252, 120, "std")
    return (s - m) / sd.replace(0, np.nan)


def _trail_rank(s: pd.Series) -> pd.Series:
    """Today against the trailing RANK_N sessions before it: share of them it beats."""
    v = s.to_numpy(dtype="float64")
    if not len(v):
        return pd.Series(np.nan, index=s.index)
    win = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([np.full(RANK_N, np.nan), v])[:-1], RANK_N)
    cnt = np.isfinite(win).sum(axis=1)
    with np.errstate(invalid="ignore"):
        less = (win < v[:, None]).sum(axis=1)
    out = np.where((cnt >= RANK_MIN) & np.isfinite(v), less / np.maximum(cnt, 1), np.nan)
    return pd.Series(out, index=s.index)


def _label(z: pd.Series) -> np.ndarray:
    return np.where(z.isna(), "no data", np.where(z.abs() < DEAD, "flat", np.where(z > 0, "long", "short")))


def _derive(a: pd.DataFrame) -> pd.DataFrame:
    k = [a["sector"]]
    g = a.groupby("sector", sort=False)
    # ── the trend stance (rule identical to the commodity board) ──
    a["mom"] = _roll(a["ret1"], k, MOM_N, MOM_MIN, "sum")
    a["z"] = _zg(a["mom"], k)
    a["stance"] = _label(a["z"])
    a["vol21"] = _roll(a["ret1"], k, 21, 15, "std")
    a["vol63"] = _roll(a["ret1"], k, 63, 40, "std")
    # ── against the market: the same rule on the sector's return over the benchmark's ──
    a["rel1"] = a["ret1"] - a["mkt"]
    a["rmom"] = _roll(a["rel1"], k, MOM_N, MOM_MIN, "sum")
    # centred on ZERO, not on its own trailing mean: the gap to a benchmark has a natural zero, and
    # a mean-centred z called a habitual laggard 'leading' while it was still behind (-0.1 pts)
    a["rz"] = a["rmom"] / _roll(a["rmom"], k, Z_WIN, Z_MIN, "std").replace(0, np.nan)
    a["rstance"] = _label(a["rz"])
    # ── breadth behind the stance: share of its stocks moving its way over the same 21 sessions ──
    d = a["stance"].map({"long": 1.0, "short": -1.0})
    a["bback"] = (2.0 * a["breadth"] - 1.0) * d
    # ── what is unusual about this session, against the sector's own history ──
    lt = np.log(a["turn"].where(a["turn"] > 0))
    a["turn_z"] = _trail_z(lt, k)
    a["turn5_z"] = _trail_z(_roll(lt, k, 5, 4, "mean"), k)
    a["deliv_z"] = _trail_z(a["deliv"], k)
    g = a.groupby("sector", sort=False)
    a["adv_rank"] = g["adv"].transform(_trail_rank)
    lvl = np.exp(np.log1p(a["ret1"].fillna(0.0)).groupby(a["sector"]).cumsum())
    a["lvl"] = lvl
    hi = lvl.groupby(a["sector"]).transform(lambda x: x.shift().rolling(252, min_periods=200).max())
    lo = lvl.groupby(a["sector"]).transform(lambda x: x.shift().rolling(252, min_periods=200).min())
    a["hi52"] = (lvl > hi) & hi.notna()
    a["lo52"] = (lvl < lo) & lo.notna()
    a["flip"] = (a["stance"] != g["stance"].shift()) & g["stance"].shift().isin(["long", "short", "flat"])
    a["vol_ratio"] = a["vol21"] / a["vol63"]
    return a


# ── stock level: one stock per row, inside one subsector ──────────────────────────────────────
def build_stock_panel(stocks: pd.DataFrame, sector_panel: Optional[pd.DataFrame] = None,
                      sector: Optional[str] = None, sub: Optional[str] = None) -> pd.DataFrame:
    """One row per stock x session (the stock's own sessions from its first to its last print),
    the SAME stance rule on the stock's own adjusted return. `sector`/`sub` limit it to one
    subsector (the dashboard); both None = every stock (the study).

    Benchmark (`mkt`, 'vs peers') = the OTHER stocks of its subsector, capped weights, the stock
    itself left out (in a 3-stock basket the stock is up to a third of its own benchmark). A stock
    with no traded peer that day is measured against its sector's return.

    Unlike a basket, every stock with a readable return gets a reading -- an illiquid one too (it
    does not vote in the sector/subsector numbers, w0 under LIQ_MIN): `liquid` says which."""
    s = stocks
    if sector is not None:
        s = s[s["sector"].astype(str) == sector]
    if sub is not None:
        s = s[s["sub"].astype(str) == sub]
    if s.empty:
        return pd.DataFrame()
    s = s.copy()
    for c in ("sector", "sub", "symbol"):
        s[c] = s[c].astype(str)
    # peers' return: subsector capped-weight return without the stock's own share
    vw = s["w_sub"].where(s["vote"], 0.0).fillna(0.0)
    wr = (vw * s["r"].fillna(0.0))
    gk = [s["sector"], s["sub"], s["i"]]
    tot_wr = wr.groupby(gk).transform("sum")
    tot_w = vw.groupby(gk).transform("sum")
    nv = s["vote"].astype(int).groupby(gk).transform("sum")
    left = tot_w - vw
    peers = ((tot_wr - wr) / left).where((left > 1e-9) & ((nv - s["vote"].astype(int)) >= 1))
    s["bench"] = np.where(peers.notna(), "peers", "sector")
    if sector_panel is not None and len(sector_panel):
        sr = sector_panel.assign(sector=sector_panel["sector"].astype(str)).set_index(["sector", "i"])["ret1"]
        fb = sr.reindex(pd.MultiIndex.from_arrays([s["sector"], s["i"]])).to_numpy()
        peers = peers.fillna(pd.Series(fb, index=s.index))
    s["peers"] = peers
    cal = stocks.drop_duplicates("i").set_index("i")["trade_date"].sort_index()
    span = s.groupby("symbol")["i"].agg(["min", "max"])
    idx = pd.MultiIndex.from_tuples([(sym, i) for sym, (a0, a1) in span.iterrows() for i in range(a0, a1 + 1)
                                     if i in cal.index], names=["sector", "i"])
    x = s.set_index(["symbol", "i"])
    x.index.names = ["sector", "i"]
    a = pd.DataFrame(index=idx)
    r = x["r"].reindex(idx)
    a["ret1"] = r
    a["n"] = r.notna().astype(int)
    a["adv"] = (r > 0).astype(float).where(r.notna())
    a["breadth"] = (x["mom21"].reindex(idx) > 0).astype(float).where(x["mom21"].reindex(idx).notna())
    a["top_w"] = 1.0
    a["turn"] = x["turn"].reindex(idx).fillna(0.0)
    a["deliv"] = (x["deliv_per"].reindex(idx).clip(0, 100) / 100.0).where(a["turn"] > 0)
    a["mkt"] = x["peers"].reindex(idx)
    a["bench"] = x["bench"].reindex(idx).fillna("sector")
    a["w_sub"] = x["w_sub"].reindex(idx).where(x["vote"].reindex(idx).fillna(False).astype(bool), 0.0)
    a["w0"] = x["w0"].reindex(idx)
    a["liquid"] = a["w0"] >= LIQ_MIN
    a["parent"] = x["sector"].reindex(idx).groupby(level=0).transform("last") + SEP + \
        x["sub"].reindex(idx).groupby(level=0).transform("last")
    a = a.reset_index()
    a["name"] = a["sector"]
    a["trade_date"] = a["i"].map(cal)
    return _derive(a.sort_values(["sector", "i"]).reset_index(drop=True))


# ── pressure: chance the stance still stands 10 sessions on ──────────────────────────────────
# The commodity board's third input is open interest backing the side; a sector has none. Its
# pre-registered stand-in, breadth backing (`bback`), added nothing walk-forward (AUC 0.680 with,
# 0.679 without; log-loss gain t -0.46, coefficient negative in 6 of 7 years): left out. Breadth
# stays on the page as description.
FEATURES = ["lhead", "slope"]


def pressure_frame(a: pd.DataFrame) -> pd.DataFrame:
    """Per row: stance, the three trailing features and the realised 10-session survival (NaN
    where the outcome lies past the panel's end)."""
    a = a.sort_values(["sector", "trade_date"])
    g = a.groupby("sector", sort=False, observed=True)
    d = a["stance"].astype(object).map({"long": 1.0, "short": -1.0}).astype("float64")
    slope = (a["z"] - g["z"].shift(PRESS_H)) * d
    fut = g["stance"].shift(-PRESS_H)
    surv = np.where(fut.isna(), np.nan, (fut == a["stance"]).astype(float))
    return pd.DataFrame({
        "odate": g["trade_date"].shift(-PRESS_H).values,
        "sector": a["sector"].values, "trade_date": a["trade_date"].values,
        "stance": a["stance"].values, "lhead": np.log1p((a["z"].abs() - DEAD).clip(0, 6)).values,
        "slope": slope.values, "bback": a["bback"].values, "surv": surv}, index=a.index)


def logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 60) -> np.ndarray:
    """Newton-IRLS logistic fit, intercept first (the commodity board's, unchanged)."""
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        pr = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        w = np.clip(pr * (1.0 - pr), 1e-6, None)
        try:
            step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - pr))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        b = b + step
        if not np.all(np.isfinite(b)):
            return np.full(X.shape[1], np.nan)
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def pressure_model(panel: pd.DataFrame, day, min_n: int = MIN_NAMES) -> tuple:
    """(coefficients, rows) fitted on every reading whose 10-session outcome was known by `day`
    (baskets under `min_n` voting stocks out). Never borrows a calibration from after the board's
    date. The subsector board fits its own (min_n = SUB_MIN_FIT_NAMES) on the subsector panel."""
    return pressure_models(panel, [day], min_n)[day]


def pressure_models(panel: pd.DataFrame, days, min_n: int = MIN_NAMES) -> dict:
    """{day: pressure_model} for many days, the features worked out once."""
    f = pressure_frame(panel)
    f = f[(panel.loc[f.index, "n"] >= min_n) & f["stance"].isin(["long", "short"])
          & f[FEATURES].notna().all(axis=1) & pd.notna(f["surv"])]
    out = {}
    for d in days:
        t = pd.Timestamp(_day(d))
        tr = f[(f["odate"] <= t) & (f["trade_date"] > t - pd.DateOffset(years=PRESS_YEARS))]
        b = None
        if len(tr) >= PRESS_MIN_FIT and tr["surv"].nunique() > 1:
            b = logit_fit(tr[FEATURES].to_numpy(), tr["surv"].to_numpy())
        out[d] = (b if b is not None and np.all(np.isfinite(b)) else None), len(tr)
    return out


# ── measured on NSE (scripts/study_sector_stance.py, re-run 1 Jan 2027 on SCHEMA 8, 2018-07..2026-12) ──
# CONSTRUCTION: the built series against NSE's own sector indices, daily return correlation
# 0.83-0.97 (Metal 0.97, Auto 0.97, IT 0.95, FMCG 0.92, Bank 0.91, Media 0.85, Infrastructure 0.83); the same
# rule on NSE's index gives the same label 72-88% of days and the OPPOSITE side 0.1-3.8%.
#
# THE RULE ITSELF EARNS NOTHING SECTOR BY SECTOR. Each sector long/short its own stance, pooled equal
# weight, 20 bp round trip: excess over the same exposure +4.7%/yr t +0.9 (10 sessions), +0.9%/yr
# t +0.2 (21); by year -23 / -11 / +34 / -10 / -9 / +22 / -2 / +10 / -18 %/yr. A description of which
# way the sector has been moving, not a recommendation.
# ACROSS sectors there is a little: LONG sectors beat SHORT ones by +0.33% over 10 sessions (t +1.9);
# 'leading' beat 'lagging' the market (relative z centred on zero) by +0.21% over 5 sessions
# (t +3.5), +0.32% over 10 (t +2.8), +0.39% over 21 (t +1.8); 2019 negative, 2023-24
# carry it. Before costs; the label changes every ~4 sessions.
VERDICT = {"excess_10": (4.68, 0.93), "excess_21": (0.94, 0.23), "long_minus_short_10": (0.329, 1.90),
           "lead_minus_lag_5": (0.214, 3.49), "lead_minus_lag_10": (0.322, 2.84), "lead_minus_lag_21": (0.385, 1.81),
           "changes_per_yr": 39, "median_run": {"long": 4, "short": 4, "flat": 2}}

# PRESSURE TRAVELS (third market, same answer). Walk-forward, refit each January 2020-2026, 32,677
# scored sector-days, base survival 64%: AUC 0.681 (headroom alone 0.622). Bands, predicted -> realised
# survival, median sessions the stance had left: near the flip 0.40 -> 0.44, 4 · fading 0.58 -> 0.59, 8 ·
# holding 0.72 -> 0.71, 13 · firm 0.88 -> 0.83, 17 (over-confident at the top, as on MCX and NSE futures).
# THE LEVEL MOVES WITH THE MARKET: labels last longer in trending years, so it read too low in 2020-23 (62% said,
# 66% held) and too high in 2024-26 (65 -> 60). Audit 1 Jan 2027: the side, a cross term, a curve, or the recent
# survival rate as an input did not help; learning from the last two years only did, in both halves, sectors and
# subsectors (average miss 4.9 -> 3.2 and 5.8 -> 4.5 points; 3.0 -> 1.9 and 4.6 -> 3.0). About 5 points stay.
# DURATION, NOT SIZE: the stance's forward return by pressure quintile, 21 sessions, %/yr:
# +6.0 / +5.7 / +8.4 / +8.6 / +6.0 -- no ordering.
PRESS_WORDS = ((0.50, "fading"), (0.65, "holding"), (0.80, "firm"))
PRESS_FLOOR = "near the flip"
PRESS_STUDY = {"auc": 0.681, "auc_head": 0.622, "rows": 32677, "base": 0.636,
               "bands": {"near the flip": (0.40, 0.44, 4), "fading": (0.58, 0.59, 8),
                         "holding": (0.72, 0.71, 13), "firm": (0.88, 0.83, 17)},
               "fwd21_by_quintile": (6.0, 5.7, 8.4, 8.6, 6.0)}

# WHAT CHANGED TODAY. Each flag -> the next 5 / 10 sessions, episode-counted, against the SAME DAY's
# other sectors (a market day lifts every sector; against the market alone turnover and broad-rally
# days looked directional, t +2.5 / +3.1, and against the other sectors they are t +1.1 / +0.1).
# THE STRONGEST ONE, AND STILL WEAK: a sector closing at a 52-week high went on to beat the other sectors by +0.45%
# over the next 10 sessions (t +3.6, 1,497 episodes on 712 days), +0.32% over 5 (t +4.0), +0.58% over 21
# (t +2.5); positive 7 of 8 years (2019 -0.80%); 200 circular placebo shifts at best +0.37%; +0.25% after a 20 bp
# round trip. It was +0.66% (t +4.9) before SCHEMA 8: a third of it was small stocks in a burst of trading. And the
# same flag on NSE's OWN 16 sector indices since 2013, which carry no survivors' list of ours: +0.21% (t +1.3),
# within luck. Shown as a flag, not as evidence of a direction.
# SIZE, the futures board's survivor, does NOT travel: turnover day x1.05 t +1.5, turnover week
# t +0.9; volatility expanding x1.25 t +0.5. Delivery share high / low: nothing either way. A fresh flip: nothing.
CHANGE_STUDY = {"hi52_10": (0.45, 3.63, 1497), "hi52_5": (0.32, 4.01), "hi52_21": (0.58, 2.50),
                "hi52_years_pos": "7 of 8", "hi52_placebo_max": 0.37, "hi52_net": 0.25, "hi52_nse": (0.21, 1.34),
                "turn": (1.05, 1.46), "vol": (1.25, 0.50)}
TURN_Z, VOL_UP, ADV_HOT = 2.0, 1.3, 0.95

# SUBSECTORS (study section 6, 17 Dec 2026, re-run after SCHEMA 4 merged 6 duplicate names; segment
# where researched, else NSE basic industry; 281 groups). Pressure fitted on 3+ stock baskets,
# walk-forward 2020-26: AUC 0.688 on 3+ stock baskets, 0.691 on 1-2 stock ones, 0.685 on single
# stocks, calibrated in all three (firm 0.87-0.88 -> 0.82-0.84) -- shown on every row.
# 'vs sector' DOES NOT PERSIST: a subsector leading its own sector, minus one lagging it, over the
# next 5 / 10 sessions: +0.017% (t +0.5) / +0.037% (t +0.6). Which subsector leads is a record.
# 52-week high against the same sector's other subsectors: +0.11% / 10 sessions (t +1.4, 3+ stocks),
# +0.25% (t +2.4, all; 2018 and 2025 negative) -- the sector-level survivor is weak one level down,
# so the subsector table shows the flag without the star.
# STOCKS inside their subsector (study section 7, 17 Dec 2026, 1,455 stocks, 2.27M stock-sessions,
# 'vs peers' = the subsector without the stock). PRESSURE CARRIES DOWN: the subsector model scored on
# single stocks walk-forward 2020-26, AUC 0.691 liquid and illiquid (a stock-fitted model: 0.691, no
# better), calibrated (firm 0.88 -> 0.83, near the flip 0.39 -> 0.40) -- the page reuses it.
# DIRECTION REVERSES at stock level (liquid stocks, the day's long-minus-short inside each subsector):
#   own trend LONG minus SHORT, next 5 / 10 / 21 sessions vs peers: -0.12% (t -2.9) / -0.20% (t -2.5) / -0.33% (t -2.1)
#   leading minus lagging its peers:                               -0.22% (t -4.4) / -0.28% (t -3.1) / -0.38% (t -2.3)
#   survives skipping the first day (-0.17%, t -3.4) and holds in Rs 50 Cr/day+ stocks (-0.17%, t -3.1);
#   7 of 9 years negative. Small (under a delivery round trip) but the sign is the point: a stock
#   that ran ahead of its peers has tended to give some back -- LONG on a stock is not a buy.
# SURVIVORSHIP (audit 17 Dec): today's map holds 80% of 2018 turnover, 94% of 2025-26; delisted stocks
# are missing. Across ALL traded stocks (dead included) 21d lead vs the whole market -> next 5 sessions:
# +0.08% (t +1.3), survivors only +0.04%, dead only +0.23% (t +2.1: dying laggards kept lagging) -- so
# leaving the dead out tilts survivors ~0.05% toward reversal. The within-subsector reversal (-0.22%)
# is ~4x that and holds in the well-covered years (2025 -0.27%, 2026 -0.18% / 10 sessions): kept, as
# 'somewhat flattered'. Against the WHOLE market there is no reversal: it is a peer-relative effect.
# 52-week high against the same subsector's other stocks: +0.06% / 10 sessions (t +0.6) -- nothing;
# 52-week low -0.33% (t -1.5) -- nothing.
# The numbers below are the re-run on SCHEMA 8 (1 Jan 2027); the text above is the first run, same conclusions.
STOCK_STUDY = {"auc": 0.690, "firm": (0.88, 0.84), "own_5": (-0.124, -2.63), "own_10": (-0.206, -2.43),
               "lead_5": (-0.226, -4.41), "lead_10": (-0.272, -2.99), "lead_21": (-0.368, -2.26),
               "lead_5_skip1": (-0.168, -3.37), "lead_5_big": (-0.169, -3.14), "years_neg": "7 of 9",
               "hi52_10": (0.02, 0.17)}

SUB_STUDY = {"auc_3plus": 0.690, "auc_small": 0.691, "auc_single": 0.685,
             "lead_lag_5": (0.031, 0.94), "lead_lag_10": (0.062, 1.03), "hi52_10": (0.13, 1.66)}


def press_word(v) -> str:
    if v is None or pd.isna(v):
        return "—"
    w = PRESS_FLOOR
    for edge, x in PRESS_WORDS:
        if v >= edge:
            w = x
    return w


def _day(d) -> date:
    return pd.Timestamp(d).date()


# ── the board ──────────────────────────────────────────────────────────────────────────────
def _tenure(st: np.ndarray, ret: np.ndarray, dates: np.ndarray) -> dict:
    cur = st[-1]
    run = len(st) - 1
    while run > 0 and st[run - 1] == cur:
        run -= 1
    after = np.nan_to_num(ret[run + 1:])
    pnl = float(np.prod(1.0 + after) - 1.0) if len(after) else 0.0
    d = {"long": 1, "short": -1}.get(cur, 0)
    return {"sessions": len(st) - run, "flip": pd.Timestamp(dates[run]), "since": pnl,
            "worked": d * pnl if d else np.nan, "censored": run == 0 or st[run - 1] == "no data",
            "prev": st[run - 1] if run > 0 else None}


def board(panel: pd.DataFrame, stocks: pd.DataFrame, day, model=None, level: str = "sector",
          parent: Optional[str] = None, min_n: int = MIN_NAMES) -> pd.DataFrame:
    """One row per group on `day` (its last session on or before it), every fact the table
    prints, sorted: LONG by pressure, then SHORT by pressure, then FLAT, then no reading.

    level 'sub' with `parent` = one sector's subsectors (`panel` = the subsector panel); `min_n`
    = fewest voting stocks (median of 21 sessions) before a basket is called thin."""
    day = pd.Timestamp(_day(day))
    p = panel[panel["trade_date"] <= day]
    if parent is not None and "parent" in p:
        p = p[p["parent"] == parent]
    if p.empty:
        return pd.DataFrame()
    d0 = p["trade_date"].max()
    lead = _leaders(stocks, d0, level, parent)
    own = _window(stocks, d0) if level == "sector" else {}
    rows = []
    for sec, g in p.groupby("sector", sort=True, observed=True):
        g = g.sort_values("trade_date")
        n = g.iloc[-1]
        if n["trade_date"] != d0:
            continue
        ten = _tenure(g["stance"].astype(object).to_numpy(), g["ret1"].to_numpy(dtype="float64"),
                      g["trade_date"].to_numpy())
        rten = _tenure(g["rstance"].astype(object).to_numpy(), g["rel1"].to_numpy(dtype="float64"),
                       g["trade_date"].to_numpy())
        f = pressure_frame(g.tail(PRESS_H + 1)).iloc[-1]
        pr = np.nan
        if model is not None and n["stance"] in ("long", "short") and \
                np.all(np.isfinite([f[c] for c in FEATURES])):
            x = np.array([1.0] + [f[c] for c in FEATURES])
            pr = float(1.0 / (1.0 + np.exp(-np.clip(x @ model, -30, 30))))
        tail = g.tail(MOM_N)
        rows.append({
            "sector": str(sec), "name": str(n["name"]) if "name" in n else str(sec),
            "parent": str(n["parent"]) if "parent" in n else None, "trade_date": n["trade_date"],
            "turn_cr": float(tail["turn"].median()), "turn_today": float(n["turn"]),
            "n": int(n["n"]), "n_med": float(tail["n"].median()), "top_w": n["top_w"],
            "stance": n["stance"], "z": n["z"], "mom": n["mom"],
            **ten, "pressure": pr, "press_word": press_word(pr),
            "breadth": n["breadth"], "bback": n["bback"],
            "rstance": n["rstance"], "rz": n["rz"], "rmom": n["rmom"],
            "r_sessions": rten["sessions"], "r_flip": rten["flip"],
            "ret1": n["ret1"], "adv": n["adv"], "turn_z": n["turn_z"], "turn5_z": n["turn5_z"],
            "deliv": n["deliv"], "deliv_z": n["deliv_z"], "adv_rank": n["adv_rank"],
            "vol_ratio": n["vol_ratio"], "hi52": bool(n["hi52"]), "lo52": bool(n["lo52"]),
            "flip_today": bool(n["flip"]), "lvl": n["lvl"],
            **({"liquid": bool(n["liquid"]), "w_sub": float(n["w_sub"]), "w0": float(n["w0"]),
                "bench": str(n["bench"]), "listed": int(g["ret1"].notna().sum()), "deliv_today": n["deliv"]}
               if level == "stock" else {}),
            **lead.get(str(sec), {"lead": None, "lead_pts": np.nan, "lag": None, "lag_pts": np.nan,
                                  "members": []}),
            **(_alone(own.get(str(sec)), g) if level == "sector" else {}),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["thin"] = out["n_med"] < min_n
    out["changed"] = [_changed(r) for r in out.itertuples()]
    order = out["stance"].map({"long": 0, "short": 1, "flat": 2}).fillna(3)
    key = np.where(out["stance"].isin(["long", "short"]),
                   -out["pressure"].fillna(-1.0) * 10 - out["z"].abs().fillna(0) / 100,
                   -out["z"].fillna(-99))
    # subsectors: a one- or two-stock row is that stock, not a business line -- inside each side the
    # real baskets come first, the thin rows after them (still by pressure)
    # stocks: the liquid ones (they count in the subsector's move) first, then the illiquid
    thin = out["thin"].astype(int) if level == "sub" else (~out["liquid"]).astype(int) if level == "stock" else 0
    out = out.assign(_o=order, _t=thin, _k=key).sort_values(["_o", "_t", "_k"]).drop(columns=["_o", "_t", "_k"])
    return out.reset_index(drop=True)


def stock_board(stocks: pd.DataFrame, sector_panel: pd.DataFrame, day, model, sector: str, sub: str) -> tuple:
    """(board, idle): one subsector's stocks on `day`, the same table (pressure from the SUBSECTOR
    model -- measured to carry to single stocks), liquid stocks first inside each side; `idle` = its
    stocks that printed in the last 21 sessions but not on this one (suspended, or no trade)."""
    k = build_stock_panel(stocks, sector_panel, sector, sub)
    if k.empty:
        return pd.DataFrame(), []
    k = k[k["trade_date"] <= pd.Timestamp(_day(day))]
    if k.empty:
        return pd.DataFrame(), []
    b = board(k, None, day, model=model, level="stock", min_n=1)
    b = _with_prices(b)
    i0 = int(k["i"].max())
    last = k.groupby("sector")["i"].max()
    idle = sorted(last[(last < i0) & (last > i0 - MOM_N)].index.astype(str))
    return b, idle

def stance_prices(rows: pd.DataFrame) -> pd.DataFrame:
    """Per stock row of a board (columns sector = symbol, flip, trade_date): the close on the board's
    day (`px_now`), the close on the day the current label appeared (`px_flip`, on TODAY's share
    basis: a split / bonus / demerger after the flip divides it, as adjusted_returns.back_adjust
    does), and the raw printed close of that day (`px_flip_raw`). Renamed tickers: the old name's
    rows count. Missing print (a gap) -> the last close on or before that day."""
    out = pd.DataFrame(index=rows.index, columns=["px_now", "px_flip", "px_flip_raw"], dtype="float64")
    if rows.empty:
        return out
    from src.analytics.adjusted_returns import back_adjust
    names = _names()
    back: dict = {}
    for o, n in names.items():
        back.setdefault(n, []).append(o)
    syms = [str(x) for x in rows["sector"]]
    look = sorted(set(syms) | {o for s in syms for o in back.get(s, [])})
    d1 = pd.Timestamp(rows["trade_date"].max())
    d0 = pd.Timestamp(rows["flip"].min()) - pd.Timedelta(days=10)
    ph = ", ".join("?" * len(look))
    px = query_dataframe(
        f"""SELECT symbol, trade_date, open_price o, close_price c, prev_close pc FROM daily_data
            WHERE series = 'EQ' AND symbol IN ({ph}) AND trade_date BETWEEN ? AND ?""",
        [*look, d0.date(), d1.date()])
    if px.empty:
        return out
    px["symbol"] = px["symbol"].astype(str).map(lambda s: names.get(s, s))
    px["trade_date"] = pd.to_datetime(px["trade_date"]).astype("datetime64[ns]")
    px = px.sort_values(["symbol", "trade_date", "c"]).drop_duplicates(["symbol", "trade_date"], keep="last")
    for c in ("o", "c", "pc"):
        px[c] = pd.to_numeric(px[c], errors="coerce").astype("float64")
    raw = px.set_index(["symbol", "trade_date"])["c"]
    adj = back_adjust(px[["symbol", "trade_date", "o", "c", "pc"]].copy()).set_index(["symbol", "trade_date"])["c"]
    for ix, s, fd, td in zip(rows.index, syms, rows["flip"], rows["trade_date"]):
        if s not in raw.index.get_level_values(0):
            continue
        r_, a_ = raw.loc[s], adj.loc[s]
        now = r_[r_.index <= pd.Timestamp(td)]
        if len(now):
            out.loc[ix, "px_now"] = float(now.iloc[-1])
        if pd.notna(fd):
            at = r_.index <= pd.Timestamp(fd)
            if at.any():
                out.loc[ix, "px_flip_raw"] = float(r_[at].iloc[-1])
                # adjusted to the board day's basis: the adjust ran up to d1, re-base to the board day
                k_now = a_[a_.index <= pd.Timestamp(td)]
                f = float(now.iloc[-1] / k_now.iloc[-1]) if len(now) and len(k_now) and k_now.iloc[-1] else 1.0
                out.loc[ix, "px_flip"] = float(a_[at].iloc[-1]) * f
    return out


def _with_prices(b: pd.DataFrame) -> pd.DataFrame:
    """Prices on a stock board; 'Since the flip' re-read from them so the three columns agree (the
    return-sum version skips a stock's gap days)."""
    if b.empty:
        return b
    try:
        pr = stance_prices(b)
    except Exception:                                                  # noqa: BLE001 - page still draws
        return b.assign(px_now=np.nan, px_flip=np.nan, px_flip_raw=np.nan)
    b = b.join(pr)
    ok = b["px_now"].notna() & b["px_flip"].gt(0)
    since = b["px_now"] / b["px_flip"] - 1.0
    b.loc[ok, "since"] = since[ok]
    d = b["stance"].map({"long": 1.0, "short": -1.0})
    b.loc[ok, "worked"] = (d * since)[ok]
    return b


def stock_board_then(stocks: pd.DataFrame, sector_panel: pd.DataFrame, d0, d1, model, sector: str,
                     sub: str) -> tuple:
    """Back date: one subsector's stocks as the board read them on `d0` (only data up to d0, prices
    of d0) joined with what each did up to `d1` -- replay columns (held10, flip_n, flip_date,
    flip_to, hold_sig / hold_ret, st_end, after) and the close on d1 against d0's close on d1's
    share basis (`px_end`, `px_d0`, `move_end`). Nothing after d0 feeds the d0 reading."""
    b, idle = stock_board(stocks, sector_panel, d0, model, sector, sub)
    if b.empty:
        return b, idle
    k = build_stock_panel(stocks, sector_panel, sector, sub)
    rp = replay(k, b["trade_date"].iloc[0], d1, b)
    rp = rp.drop(columns=[c for c in ("stance", "pressure", "press_word", "rstance") if c in rp])
    b = b.merge(rp, on="sector", how="left")
    end = pd.Timestamp(_day(d1))
    try:
        pr = stance_prices(b.assign(flip=b["trade_date"], trade_date=end))
        b["px_end"], b["px_d0"] = pr["px_now"].to_numpy(), pr["px_flip"].to_numpy()
    except Exception:                                                  # noqa: BLE001 - page still draws
        b["px_end"], b["px_d0"] = np.nan, np.nan
    b["move_end"] = b["px_end"] / b["px_d0"] - 1.0
    return b, idle

def _leaders(stocks: pd.DataFrame, d0, level: str = "sector", parent: Optional[str] = None) -> dict:
    """Per group, the stock that added most to its 21-session move and the one that took most
    away, in percentage points of the group's move (sum of weight x return, session by session),
    and the group's voting stocks today, biggest weight first (`members`)."""
    if stocks is None or stocks.empty:
        return {}
    i0 = stocks.loc[stocks["trade_date"] == d0, "i"]
    if i0.empty:
        return {}
    i0 = int(i0.iloc[0])
    w = stocks[(stocks["i"] > i0 - MOM_N) & (stocks["i"] <= i0) & stocks["vote"]]
    if parent is not None:
        w = w[w["sector"].astype(str) == parent]
    if w.empty:
        return {}
    wcol = "w" if level == "sector" else "w_sub"
    key = _group_key(w, level)
    c = (w[wcol] * w["r"]).groupby([key, w["symbol"].astype(str)]).sum()
    today = w[w["i"] == i0]
    mem: dict = {}
    srt = today.assign(symbol=today["symbol"].astype(str)).sort_values([wcol, "symbol"], ascending=[False, True])   # equal weights: by name
    for k_, sym in zip(_group_key(srt, level), srt["symbol"].astype(str)):
        mem.setdefault(k_, []).append(sym)
    out = {}
    for sec, s in c.groupby(level=0):
        s = s.droplevel(0).sort_values()
        out[sec] = {"lead": s.index[-1], "lead_pts": float(s.iloc[-1]),
                    "lag": s.index[0], "lag_pts": float(s.iloc[0]), "members": mem.get(sec, [])}
    return out


def _window(stocks: Optional[pd.DataFrame], d0) -> dict:
    """{sector: its voting stocks' rows of the MOM_N sessions up to `d0`, weight in `_w`}."""
    if stocks is None or stocks.empty:
        return {}
    i0 = stocks.loc[stocks["trade_date"] == d0, "i"]
    if i0.empty:
        return {}
    i0 = int(i0.iloc[0])
    w = stocks[(stocks["i"] > i0 - MOM_N) & (stocks["i"] <= i0) & stocks["vote"]]
    return {str(k): x.assign(_w=x["w"]) for k, x in w.groupby(w["sector"].astype(str))}


def _alone(w: Optional[pd.DataFrame], g: pd.DataFrame) -> dict:
    """Does one stock carry the row's label? `w` = the row's voting stocks over the 21 sessions, `g` = its panel rows.
    Each stock is taken out in turn (the others' weights scaled up to fill its place) and the same rule read again.

    {"alone": the stock, "alone_pts": its part of the move, "alone_mom" / "alone_label": the move and the label without
    it, "alone_flips"}. Named when the label changes without it (the largest such stock), else when it made half the
    move or more; None otherwise."""
    none = {"alone": None, "alone_pts": np.nan, "alone_mom": np.nan, "alone_label": None, "alone_flips": False}
    mom = g["mom"].astype("float64").tail(Z_WIN)
    now, lab, sd = mom.iloc[-1], str(g["stance"].iloc[-1]), mom.std()
    if w is None or w.empty or lab == "no data" or not (np.isfinite(now) and sd > 0):
        return none
    t = w.assign(symbol=w["symbol"].astype(str), c=w["_w"] * w["r"]).pivot(index="i", columns="symbol", values=["_w", "c"])
    ret = g.tail(MOM_N).set_index("i")["ret1"].astype("float64")
    wt, c = (t[x].astype("float64").fillna(0.0).reindex(ret.index, fill_value=0.0) for x in ("_w", "c"))
    left = 1.0 - wt
    rest = c.rsub(ret, axis=0).div(left.where(left > 1e-6)).sum(min_count=MOM_MIN)
    lb = pd.Series(_label((rest - mom.mean()) / sd), index=rest.index)
    pts = c.sum()
    flips = pts[(lb != lab) & (lb != "no data")]
    if len(flips):
        x = flips.abs().idxmax()
    else:
        x = (pts * np.sign(now)).idxmax()
        if lab == "flat" or not pts[x] / now >= 0.5 or not np.isfinite(rest[x]):
            return none
    return {"alone": x, "alone_pts": float(pts[x]), "alone_mom": float(rest[x]), "alone_label": str(lb[x]),
            "alone_flips": bool(len(flips))}


def _changed(r) -> list:
    """'What changed today', calendar facts first, then the flags strongest-measured first."""
    out = []
    if r.flip_today and r.prev is not None and r.prev != "no data":
        out.append(f"stance turned {r.stance.upper()} today (was {r.prev.upper()})")
    if r.hi52:
        out.append("sector at a 52-week high")
    if r.lo52:
        out.append("sector at a 52-week low")
    if np.isfinite(r.turn_z) and r.turn_z >= TURN_Z:
        out.append(f"turnover {r.turn_z:.1f}σ above its year")
    if np.isfinite(r.turn5_z) and r.turn5_z >= TURN_Z:
        out.append(f"turnover running {r.turn5_z:.1f}σ high all week")
    if np.isfinite(r.vol_ratio) and r.vol_ratio >= VOL_UP:
        out.append(f"volatility expanding ({r.vol_ratio:.2f}× its 3-month)")
    # a share of 1 or 2 stocks is 0%, 50% or 100% every day: no breadth word under MIN_NAMES
    if np.isfinite(r.adv_rank) and np.isfinite(r.adv) and r.n >= MIN_NAMES:
        if r.adv_rank >= ADV_HOT:
            out.append(f"broad rally: {r.adv:.0%} of its stocks rose")
        elif r.adv_rank <= 1 - ADV_HOT:
            out.append(f"broad fall: {1 - r.adv:.0%} of its stocks fell")
    if np.isfinite(r.deliv_z) and abs(r.deliv_z) >= TURN_Z:
        out.append(f"delivery share {'high' if r.deliv_z > 0 else 'low'} ({r.deliv_z:+.1f}σ vs its year)")
    return out


# ── backtest: what the board said on a past session, and what happened after it ───────────
def replay(panel: pd.DataFrame, d0, d1, said: pd.DataFrame) -> pd.DataFrame:
    """For each sector row of the board on `d0`, what the sector did over the sessions after d0,
    up to d1. Uses only rows after d0, never feeds anything back into the d0 reading."""
    d0, d1 = pd.Timestamp(_day(d0)), pd.Timestamp(_day(d1))
    s = panel[(panel["trade_date"] > d0) & (panel["trade_date"] <= d1)]
    out = []
    for r in said.itertuples():
        g = s[s["sector"] == r.sector].sort_values("trade_date")
        st0 = r.stance
        d = {"long": 1.0, "short": -1.0}.get(st0, np.nan)
        lab = g["stance"].astype(object).to_numpy()
        ret = np.nan_to_num(g["ret1"].to_numpy(dtype="float64"))
        rel = np.nan_to_num(g["rel1"].to_numpy(dtype="float64"))
        path = np.cumprod(1.0 + ret) - 1.0 if len(ret) else np.array([])
        rpath = np.cumsum(rel) if len(rel) else np.array([])
        n = len(g)
        ch = np.flatnonzero(lab != st0) if st0 != "no data" else np.array([], dtype=int)
        k = int(ch[0]) if len(ch) else None
        end = (k + 1) if k is not None else n
        hold = path[:end]
        sig = hold * (d if np.isfinite(d) else 1.0)
        out.append({
            "sector": r.sector, "stance": st0, "pressure": r.pressure, "press_word": r.press_word,
            "rstance": r.rstance, "after": n,
            "flip_n": (k + 1) if k is not None else np.nan,
            "flip_date": g["trade_date"].iloc[k] if k is not None else pd.NaT,
            "flip_to": lab[k] if k is not None else None,
            "held10": (None if st0 == "no data" or n < PRESS_H else bool(lab[PRESS_H - 1] == st0)),
            "hold_sig": float(hold[-1] * d) if len(hold) and np.isfinite(d) else np.nan,
            "hold_ret": float(hold[-1]) if len(hold) else np.nan,
            "best": float(sig.max()) if len(sig) else np.nan,
            "worst": float(sig.min()) if len(sig) else np.nan,
            "r10": float(path[PRESS_H - 1]) if n >= PRESS_H else np.nan,
            "rel10": float(rpath[PRESS_H - 1]) if n >= PRESS_H else np.nan,
            "r_end": float(path[-1]) if n else np.nan,
            "rel_end": float(rpath[-1]) if n else np.nan,
            "st_end": lab[-1] if n else None,
        })
    return pd.DataFrame(out)


# ── cache: built once per cash file and kept on disk ─────────────────────────────────────────
SCHEMA = 8      # bump on any change to how the panel is built (2: subsector level, 3: zero-centred rz,
                # 4: duplicate subsector names merged, config/subsector_merge.csv, 5: every stock row
                # kept with turnover / delivery / liquidity -- the stock drill-down, 8: weights held to the
                # year's turnover, a long gap starts the turnover record again)
_KEEP_S = ["symbol", "sector", "sub", "trade_date", "i", "r", "w", "w_sub", "vote",
           "turn", "deliv_per", "w0", "mom21"]
_MEM: dict = {}
SUB_MIN_FIT_NAMES = 3   # subsector rows the pressure fit learns from: 3+ voting stocks
SUB_MIN_NAMES = 3       # under this a subsector is a thin basket (1 = a single stock)


def _cache_dir():
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "data" / "sector_stance"
    d.mkdir(parents=True, exist_ok=True)
    return d


def latest_session() -> Optional[date]:
    d = query_dataframe("SELECT MAX(trade_date) d FROM daily_data WHERE series = 'EQ'", [])
    return None if d.empty or pd.isna(d["d"].iloc[0]) else _day(d["d"].iloc[0])


def file_stamp(day) -> str:
    """The data's identity: the newest session and its row count, every EQ row, every delivery figure
    (loaded after the prices, by an update that adds no row), the taxonomy and segments, the corporate-action list -- a corrected price, a backfill,
    a re-mapped stock or a new bonus builds a new panel."""
    q = query_dataframe(
        """SELECT (SELECT COUNT(*) FROM daily_data WHERE series = 'EQ' AND trade_date = ?) n,
                  (SELECT COUNT(*) FROM daily_data WHERE series = 'EQ') tot,
                  (SELECT COUNT(*) FROM corp_actions) ca,
                  (SELECT SUM(hash(symbol || '|' || COALESCE(sector, '') || '|' || COALESCE(industry, '')))
                     % 1000000 FROM v_sector_master) tx,
                  (SELECT COUNT(*) FROM index_data WHERE index_name = ?) b,
                  (SELECT COUNT(*) FROM daily_data WHERE series = 'EQ' AND deliv_per > 0) dl,
                  (SELECT SUM(CAST(ROUND(close_price * 100) AS BIGINT)) + 3 * SUM(CAST(ROUND(prev_close * 100) AS BIGINT))
                          + 7 * SUM(CAST(ROUND(COALESCE(deliv_per, 0) * 100) AS BIGINT))
                     FROM daily_data WHERE series = 'EQ') px""", [day, BENCH])
    v = [int(x) if pd.notna(x) else 0 for x in q.iloc[0].tolist()]
    try:
        g = query_dataframe("SELECT SUM(hash(symbol || '|' || COALESCE(segment, ''))) % 1000000 h FROM stock_segments", [])
        v.append(int(g["h"].iloc[0] or 0))
    except Exception:                                                  # noqa: BLE001
        v.append(0)
    v += [_file_crc(_MERGE_FILE), _file_crc(_CHANGES_FILE), _file_crc(_MERGED_FILE)]
    return f"v{SCHEMA}_{pd.Timestamp(day):%Y%m%d}_" + "_".join(str(x) for x in v)


def _compact(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    for c in p.columns:
        if p[c].dtype == "float64" and c not in ("lvl",):
            p[c] = p[c].astype("float32")
    for c in ("sector", "parent", "name", "stance", "rstance"):
        if c in p:
            p[c] = p[c].astype("category")
    return p


def get_panel(end: Optional[date] = None) -> tuple:
    """(sector panel, stock frame, subsector panel) through the newest cash file. Every reading is
    trailing, so rows up to an earlier session are what that session could have computed: one
    panel serves the back-date picker too."""
    end = end or latest_session()
    empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    if end is None:
        return empty
    key = file_stamp(end)
    if key in _MEM:
        return _MEM[key]
    d = _cache_dir()
    files = [d / f"{x}_{key}.parquet" for x in ("panel", "stocks", "subs")]
    out = None
    if all(f.exists() for f in files):
        try:
            out = tuple(pd.read_parquet(f) for f in files)
        except Exception:                                              # noqa: BLE001 - rebuild
            out = None
    if out is None:
        s = build_stocks(end)
        if s.empty:
            return empty
        p = build_panel(s)
        sp = build_panel(s, level="sub", parent=p)
        s = s[_KEEP_S].copy()          # every row: the stock table shows illiquid stocks too
        for c in ("symbol", "sector", "sub"):
            s[c] = s[c].astype("category")
        for c in ("r", "w", "w_sub", "turn", "deliv_per", "w0", "mom21"):
            s[c] = s[c].astype("float32")
        out = (p, s, _compact(sp))
        for f, x in zip(files, out):
            tmp = f.with_suffix(".tmp")
            x.to_parquet(tmp, index=False)
            tmp.replace(f)
        for old in d.glob("*.parquet"):
            if old not in files:
                old.unlink(missing_ok=True)
    _MEM.clear()
    _MEM[key] = out
    return out
