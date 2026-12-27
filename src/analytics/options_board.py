"""
Options board: "who did what" at every strike, one column per trading session.

The end-of-day sibling of Equity_Intra_BTST's Index F&O Management page. There a cell is
15 minutes; here it is one session, built from the F&O bhavcopy (official closing figures,
so nothing on this board is provisional).

Traps this module exists to avoid (each was measured, 2026-11-30):

1. `fno_bhavcopy.settle_price` is NEVER read. It holds the PREVIOUS close in the UDiFF era
   (2024-07-24 on), the SAME-day settlement before that, and a wrong value on every row of
   2025-10-01 and 2026-11-23. The old page took it for today's price: on 27 Nov 2026 it
   showed "spot 26,029" with Nifty at 25,607, and ATM, straddle and range followed.
   Yesterday's premium is the previous session's own stored close.
2. `open_interest` is in SHARES, `contracts` (volume) in LOTS. Everything leaves here in
   contracts, with ONE lot size for the whole window so a lot revision is not a "position".
3. An untraded contract's `close_price` is an old price carried forward. A premium change is
   real only when the strike traded on both days; otherwise the state is "Unclear".
4. Monthly expiry = the last listed expiry of its month. "Last such weekday of the month"
   fails when a holiday moves the date (23 Nov 2026, 24 Dec 2029 were called weekly).
5. Index futures are not the index. Spot is NSE's index close.
6. A strike listed today has no yesterday: its OI is new, its side unknown.
"""
from __future__ import annotations

import time
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.data.repository import query_dataframe

__all__ = [
    "INDEX_NAME", "INDEX_ORDER", "STATE_WORD", "SHORT_WORD", "BUCKETS",
    "get_option_universe", "get_expiry_table", "get_board", "get_stock_option_scan",
    "classify_expiries", "sessions_left", "infer_lot", "prepare_chain", "build_state",
    "apply_states", "pick_center", "ladder_strikes", "listed_step", "gap_choices", "auto_gap",
    "bucket_map", "drill_strikes", "bucket_table", "strike_table", "bull_bear", "net_driver",
    "day_flow", "max_pain", "implied_vol", "session_summary", "unusual_cells", "view_ladder",
    "cycle_records", "strike_verdict", "headline", "split_center", "adjustments", "blank_prev",
    "stage_yards", "ranked_cells", "taken_back", "stage_record",
]

INDEX_NAME = {
    "NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services",
    "MIDCPNIFTY": "Nifty Midcap Select", "NIFTYNXT50": "Nifty Next 50",
    "NIFTYFPI": "Nifty India FPI 150",
}
INDEX_ORDER = list(INDEX_NAME)

BAND = 8                  # strikes either side of the centre: 17 on the ladder
BAND_MIN, BAND_MAX = 4, 20   # what the page's slider may show instead (view_ladder)
OI_FLOOR = 0.02           # a session's OI change under 2% of the strike's OI = quiet
IV_BAND = 0.5             # vol points: an IV pressure under this = unclear
TRADING_YEAR = 252.0
LOOKBACK_DAYS = 100       # calendar days of a contract's life read for the board
ALERT_X = 2.0             # x the 90th percentile of the same day-to-expiry in past expiries
ALERT_Q = 0.90
ALERT_MIN_SHARE = 0.02    # ... and at least 2% of that side's OI on the ladder
ALERT_MIN_CELLS = 60      # cells the yardstick must rest on
ALERT_EXPIRIES = 8
ALERT_MIN_LOTS = {"OPTIDX": 500, "OPTSTK": 100}   # Fin Nifty's typical cell is 2 contracts
SPOT_FUT_TOL = 0.06       # spot and the options' forward further apart than this: wrong series

BUCKETS = (("Best", 0, 3), ("Better", 4, 5), ("Good", 6, 10 ** 6))
DRILL_CUSHION = 2

# internal state -> the words on screen
STATE_WORD = {"Long build-up": "Buyers in", "Short build-up": "Writers in",
              "Short covering": "Writers out", "Long unwinding": "Buyers out",
              "Quiet": "·", "Unclear": "?"}
SHORT_WORD = {"Buyers in": "B+", "Writers in": "W+", "Writers out": "W−", "Buyers out": "B−",
              "·": "·", "?": "?"}
_NAMED = ("Long build-up", "Short build-up", "Short covering", "Long unwinding")
_BULL = {"CE": ("Long build-up", "Short covering"), "PE": ("Short build-up", "Long unwinding")}

_CHAIN_COLS = ["trade_date", "K", "side", "oi", "d_oi", "px", "px0", "d_px", "vol", "high",
               "low", "is_new"]


def _day(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def _as_date(d) -> date:
    return pd.Timestamp(d).date()


# ── calendar ────────────────────────────────────────────────────────────────────────────
def _holidays() -> frozenset:
    from src.analytics.fno_stocks import _nse_holidays
    return _nse_holidays()


_CAL: dict = {}           # {repository: (read at, sorted session dates)}


def _session_days() -> np.ndarray:
    """Every session the exchange has held (index_data), re-read every five minutes."""
    from src.data.repository import get_repository
    key = id(get_repository())
    hit = _CAL.get(key)
    if hit is None or time.time() - hit[0] > 300:
        try:
            d = query_dataframe("SELECT DISTINCT trade_date d FROM index_data "
                                "WHERE index_name = 'Nifty 50' ORDER BY 1")
            days = np.array([_as_date(x) for x in d["d"]], dtype=object)
        except Exception:                                              # noqa: BLE001
            days = np.array([], dtype=object)
        _CAL.clear()
        hit = _CAL[key] = (time.time(), days)
    return hit[1]


def sessions_left(day, expiry) -> int:
    """Sessions after `day` up to and including `expiry` (0 on the expiry day).

    Sessions already held are counted from the store; only the days after the last one are
    estimated from the holiday file. The file misses many 2022-24 holidays, and on it alone
    40% of replayed boards said one to seven sessions too many. The trading calendar is public
    beforehand, so counting held sessions gives a replay nothing it could not have known."""
    from src.analytics.fno_stocks import _sessions_until
    day, expiry = _as_date(day), _as_date(expiry)
    if expiry <= day:
        return 0
    cal = _session_days()
    if not len(cal) or day >= cal[-1] or day < cal[0]:
        return _sessions_until(day, expiry)
    n = int(np.searchsorted(cal, expiry, "right") - np.searchsorted(cal, day, "right"))
    return n + (_sessions_until(cal[-1], expiry) if expiry > cal[-1] else 0)


def sessions_known(expiry) -> bool:
    """Does the holiday file cover the expiry's year? Beyond it the count ignores holidays."""
    return any(h.year == _as_date(expiry).year for h in _holidays())


def classify_expiries(expiries) -> dict:
    """{expiry: 'monthly' | 'weekly'} — monthly is the last listed expiry of its month."""
    ds = sorted({_as_date(e) for e in expiries})
    last = {}
    for e in ds:
        last[(e.year, e.month)] = e
    return {e: ("monthly" if last[(e.year, e.month)] == e else "weekly") for e in ds}


# ── lot size ────────────────────────────────────────────────────────────────────────────
def infer_lot(df: pd.DataFrame) -> Optional[int]:
    """Contract size from one day's rows of ONE expiry, or None.

    NSE's turnover is notional (strike + premium) x shares, so turnover / contracts /
    (strike + premium) is the lot within a couple of percent; the whole number near it that
    divides the OI figures is the lot. The bare greatest common divisor is not enough: the
    29-Dec-2026 Nifty chain holds positions from the old 75 lot, and its divisor is 5."""
    if df is None or df.empty:
        return None
    oi = df["open_interest"].to_numpy(dtype="float64")
    oi = oi[np.isfinite(oi) & (oi > 0)].astype("int64")
    t = df[(df["contracts"] > 0) & (df["value_lacs"] > 0)]
    est = np.nan
    if len(t):
        base = t["strike_price"] + t["close_price"].fillna(0.0)
        r = t["value_lacs"] * 1e5 / (t["contracts"] * base.where(base > 0))
        r = r.replace([np.inf, -np.inf], np.nan).dropna()
        if len(r):
            est = float(r.median())
    if not np.isfinite(est) or est < 1:
        g = int(np.gcd.reduce(oi)) if len(oi) else 0
        return g if g > 1 else None
    # few traded rows, or a chain of a handful of strikes: OI divides by too many numbers
    lo, hi = max(1, int(np.floor(est * 0.96))), int(np.ceil(est * 1.04))
    best, score = None, (-1.0, 0.0)
    for c in range(lo, hi + 1):
        s = (round(float((oi % c == 0).mean()), 3) if len(oi) else 0.0, -abs(c - est))
        if s > score:
            best, score = c, s
    return best if score[0] >= 0.5 else max(1, int(round(est)))


# ── chain ───────────────────────────────────────────────────────────────────────────────
def prepare_chain(raw: pd.DataFrame, lot: Optional[int], sessions=None) -> pd.DataFrame:
    """Long frame, one row per session x strike x side, OI and volume in contracts.

    d_oi is today's OI minus the previous session's stored OI; a strike with no previous row
    uses the file's own change. d_px needs a trade on both days. When the previous session is
    missing from the store (`sessions` = the exchange's sessions) the OI change is the file's
    (that stays one day's) and the premium change is unknown."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_CHAIN_COLS)
    r = raw.copy()
    r["trade_date"] = pd.to_datetime(r["trade_date"]).astype("datetime64[ns]")
    r = r[r["option_type"].isin(["CE", "PE"])]
    for c in ("strike_price", "open_interest", "chg_in_oi", "close_price", "contracts",
              "high_price", "low_price"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    r = r.dropna(subset=["strike_price"]).drop_duplicates(
        ["trade_date", "strike_price", "option_type"], keep="last")
    r = r.sort_values(["option_type", "strike_price", "trade_date"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(set(pd.to_datetime(sessions)) if sessions is not None
                                   and len(sessions) else set(r["trade_date"]))).astype("datetime64[ns]")
    days = days.union(pd.DatetimeIndex(r["trade_date"].unique()))
    before = pd.Series(days, index=days).shift()
    g = r.groupby(["option_type", "strike_price"], sort=False)
    p_day, p_oi = g["trade_date"].shift(), g["open_interest"].shift()
    p_px, p_vol = g["close_price"].shift(), g["contracts"].shift()
    # the same strike's previous row counts only when it IS the previous session
    adj = p_day.notna() & (p_day == r["trade_date"].map(before))
    size = float(lot or 1)
    vol = r["contracts"].fillna(0.0)
    d_oi = (r["open_interest"] - p_oi).where(adj, r["chg_in_oi"])
    px = r["close_price"].where((vol > 0) & (r["close_price"] > 0))
    px0 = p_px.where(adj & (p_vol > 0) & (p_px > 0))
    out = pd.DataFrame({
        "trade_date": r["trade_date"], "K": r["strike_price"], "side": r["option_type"],
        "oi": r["open_interest"].fillna(0.0) / size, "d_oi": d_oi / size,
        "px": px, "px0": px0, "d_px": px - px0, "vol": vol,
        "high": r["high_price"].where(vol > 0), "low": r["low_price"].where(vol > 0),
        "is_new": ~adj & (r["open_interest"].fillna(0) > 0)
        & ((r["open_interest"] - r["chg_in_oi"]).abs() < 0.5)})
    return out.reset_index(drop=True)


# ── implied volatility ──────────────────────────────────────────────────────────────────
def _ncdf(x: np.ndarray) -> np.ndarray:
    """Normal CDF (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7). scipy is not a dependency."""
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-z * z)
    return np.where(x >= 0, 0.5 * (1 + e), 0.5 * (1 - e))


def _black(F, K, T, v, call) -> np.ndarray:
    s = v * np.sqrt(T)
    d1 = np.log(F / K) / s + s / 2
    c = F * _ncdf(d1) - K * _ncdf(d1 - s)
    return np.where(call, c, c - (F - K))


def implied_vol(px, F, K, T, call) -> np.ndarray:
    """Black-76 volatility in %, NaN where the price holds none (under intrinsic, no time)."""
    px, F, K, T = (np.asarray(x, dtype="float64") for x in (px, F, K, T))
    call = np.asarray(call, dtype=bool)
    px, F, K, T, call = np.broadcast_arrays(px, F, K, T, call)
    with np.errstate(all="ignore"):
        intr = np.where(call, np.maximum(F - K, 0), np.maximum(K - F, 0))
        ok = np.isfinite(px) & np.isfinite(F) & (F > 0) & (K > 0) & (T > 0) & (px > intr + 1e-6)
        F_, K_, T_ = np.where(ok, F, 1.0), np.where(ok, K, 1.0), np.where(ok, T, 1.0)
        lo, hi = np.full(px.shape, 1e-3), np.full(px.shape, 5.0)
        for _ in range(50):
            mid = (lo + hi) / 2
            up = _black(F_, K_, T_, mid, call) < px
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    v = (lo + hi) / 2
    return np.where(ok & (v < 4.95) & (v > 2e-3), v * 100, np.nan)


def _wide(day: pd.DataFrame, val: str) -> pd.DataFrame:
    """strike x (CE, PE) for one session (pivot_table is 7x slower and this runs per session)."""
    s, k, v = day["side"].to_numpy(), day["K"].to_numpy(), day[val].to_numpy(dtype="float64")
    c, p = s == "CE", s == "PE"
    return pd.DataFrame({"CE": pd.Series(v[c], index=k[c]),
                         "PE": pd.Series(v[p], index=k[p])}).sort_index()


def forward_level(day_chain: pd.DataFrame, spot: Optional[float], n: int = 7) -> float:
    """The level the options themselves price: median of K + call − put near the money."""
    w = _wide(day_chain, "px").dropna()
    if w.empty:
        return np.nan
    dist = (pd.Series(w.index, index=w.index) - spot).abs() if spot and np.isfinite(spot) \
        else (w["CE"] - w["PE"]).abs()
    w = w.loc[dist.sort_values(kind="stable").index[:n]]
    return float(np.median(w.index.to_numpy() + w["CE"].to_numpy() - w["PE"].to_numpy()))


def add_iv(chain: pd.DataFrame, F: dict, T: dict) -> pd.DataFrame:
    """One IV per strike and session, from the out-of-the-money side (put-call parity ties
    the two sides; the in-the-money one carries a stale last price), and `ivp`: the IV change
    since the previous session with the slide along the smile taken out."""
    c = chain.copy()
    f, t = c["trade_date"].map(F).astype("float64"), c["trade_date"].map(T).astype("float64")
    otm = np.where(c["side"] == "CE", c["K"] >= f, c["K"] < f)
    iv = implied_vol(c["px"], f, c["K"], t, c["side"] == "CE")
    smile = (c.assign(iv=np.where(otm, iv, np.nan)).dropna(subset=["iv"])
             .drop_duplicates(["trade_date", "K"]).set_index(["trade_date", "K"])["iv"])
    key = pd.MultiIndex.from_arrays([c["trade_date"], c["K"]])
    c["iv"] = smile.reindex(key).to_numpy() if len(smile) else np.nan
    c["ivp"] = np.nan
    if not len(smile):
        return c
    days = sorted(c["trade_date"].unique())
    tab = smile.unstack("K").reindex(days)
    for a, b in zip(days[:-1], days[1:]):
        s0 = tab.loc[a].dropna()
        if len(s0) < 3 or not np.isfinite(F.get(b, np.nan)) or not np.isfinite(F.get(a, np.nan)):
            continue
        slope = pd.Series(np.gradient(s0.to_numpy(), s0.index.to_numpy(dtype="float64")), s0.index)
        press = tab.loc[b] - s0 + slope * (F[b] - F[a])
        m = c["trade_date"] == b
        c.loc[m, "ivp"] = c.loc[m, "K"].map(press).to_numpy()
    return c


# ── who did what ────────────────────────────────────────────────────────────────────────
def build_state(side: str, d_oi, d_x, oi, by: str = "premium", floor: float = OI_FLOOR) -> tuple:
    """(state, lean) for one strike-side on one day. lean +1 helps the underlying up.

    OI up, price up = buyers in; OI up, price down = writers in; OI down, price up = writers
    out; OI down, price down = buyers out. The size gate uses the larger of today's and
    yesterday's OI, so a strike emptied to zero is an exit, not 'quiet'."""
    if d_oi is None or oi is None or pd.isna(d_oi) or pd.isna(oi):
        return None, 0
    base = max(float(oi), float(oi) - float(d_oi))
    if base <= 0 or abs(d_oi) < floor * base:
        return "Quiet", 0
    if d_x is None or pd.isna(d_x) or d_x == 0 or (by == "IV" and abs(d_x) < IV_BAND):
        return "Unclear", 0
    if d_oi > 0:
        st = "Long build-up" if d_x > 0 else "Short build-up"
    else:
        st = "Short covering" if d_x > 0 else "Long unwinding"
    return st, (1 if st in _BULL[side] else -1)


def apply_states(chain: pd.DataFrame, by: str = "premium") -> pd.DataFrame:
    """The chain with `state`, `lean` and `word` on every row (vectorised build_state)."""
    c = chain.copy()
    if c.empty:
        return c.assign(state=pd.Series(dtype=object), lean=pd.Series(dtype=int),
                        word=pd.Series(dtype=object))
    x = c["ivp"] if by == "IV" and "ivp" in c else c["d_px"]
    base = np.maximum(c["oi"], c["oi"] - c["d_oi"])
    quiet = (base <= 0) | (c["d_oi"].abs() < OI_FLOOR * base)
    unclear = x.isna() | (x == 0) | ((by == "IV") & (x.abs() < IV_BAND))
    up, add = x > 0, c["d_oi"] > 0
    c["state"] = np.select(
        [c["d_oi"].isna(), quiet, unclear, add & up, add & ~up, ~add & up],
        ["Unclear", "Quiet", "Unclear", "Long build-up", "Short build-up", "Short covering"],
        default="Long unwinding")
    named = c["state"].isin(_NAMED)
    call = c["side"] == "CE"
    bull = np.where(call, c["state"].isin(_BULL["CE"]), c["state"].isin(_BULL["PE"]))
    c["lean"] = np.where(~named, 0, np.where(bull, 1, -1)).astype(int)
    c["word"] = c["state"].map(STATE_WORD)
    return c


def strike_verdict(lc: int, lp: int, sc=None, sp=None) -> str:
    """One plain verdict from a strike's call and put states."""
    if sc and sc == sp:
        both = {"Short build-up": "⚪ writers on both sides (range expected)",
                "Long build-up": "⚪ buyers on both sides (move expected)",
                "Short covering": "⚪ writers leaving both sides",
                "Long unwinding": "⚪ buyers leaving both sides"}
        if sc in both:
            return both[sc]
    t = lc + lp
    if t >= 2:
        return "🟢 bullish (both sides)"
    if t <= -2:
        return "🔴 bearish (both sides)"
    if t == 1:
        return "🟢 leaning bullish"
    if t == -1:
        return "🔴 leaning bearish"
    return "⚪ mixed" if lc or lp else "⚪ quiet"


# ── ladder ──────────────────────────────────────────────────────────────────────────────
def listed_step(strikes, spot: Optional[float], index: bool = False) -> Optional[float]:
    """The commonest distance between neighbouring strikes near the money. On a stock a step
    under 0.3% of the price is an adjusted strike beside a round one (195 / 195.25), not a step."""
    ks = np.array(sorted({float(k) for k in strikes}))
    if len(ks) < 2:
        return None
    if spot and np.isfinite(spot):
        i = int(np.abs(ks - spot).argmin())
        ks = ks[max(0, i - 10):i + 11]
    d = np.round(np.diff(ks), 4)
    d = d[d > 0]
    if not index and spot and np.isfinite(spot) and (d >= 0.003 * spot).any():
        d = d[d >= 0.003 * spot]
    if not len(d):
        return None
    v, n = np.unique(d, return_counts=True)
    return float(v[n.argmax()])


def on_grid(k: float, step: Optional[float]) -> bool:
    return not step or abs(k / step - round(k / step)) < 1e-6


def gap_choices(step: Optional[float], symbol: str) -> list:
    """Strike gaps offered. Indices use round 100s where the OI sits (70-81% of it on half
    the strikes); stocks use their listed gap and its multiples."""
    if not step:
        return []
    if symbol in INDEX_NAME and step <= 100 and on_grid(100.0, step) and symbol != "NIFTYFPI":
        return sorted({step, 100.0, 200.0, 500.0})
    return [step, step * 2, step * 5]


def auto_gap(choices: list, step: Optional[float], spot, straddle, symbol: str) -> Optional[float]:
    """The narrowest gap (from 100 up on indices) whose 8 strikes reach the move the straddle
    prices. Decided once for the day, so the buckets never shift under the reader."""
    usable = [g for g in choices
              if not (symbol in INDEX_NAME and 100.0 in choices and g < 100)]
    if not usable:
        return step
    if straddle and np.isfinite(straddle):
        for g in usable:
            if BAND * g >= straddle:
                return g
        return usable[-1]
    return usable[0]


def ladder_strikes(strikes, center: float, step: Optional[float], band: int = BAND) -> list:
    """Up to 17 listed strikes around `center` on the gap. Falls back to every listed strike
    when the gap leaves fewer than 5 (adjusted stock strikes such as 412.55)."""
    ks = sorted({float(k) for k in strikes})
    gk = [k for k in ks if on_grid(k, step)]
    if len(gk) < 5:
        gk = ks
    if not gk:
        return []
    i = int(np.abs(np.array(gk) - center).argmin())
    return gk[max(0, i - band):i + band + 1]


def view_ladder(board: dict, band: int = BAND) -> dict:
    """The strikes to DRAW: `band` either side of the same centre, on the same gap.

    Only the view moves. board['ladder'] (the 17 strikes the walls, "who was active", the
    yardstick of unusual moves and the cycle record are measured on) stays as it is, so
    sliding wider can never turn an ordinary day into an unusual one or move a wall.
    below / above = strikes there are on each side; a chain can end before `band` does."""
    c = board["center"]
    if c is None:
        return dict(strikes=list(board["ladder"]), below=0, above=0)
    day = board["chain"]
    day = day[day["trade_date"] == _day(board["day"])]
    oi = day.groupby("K")["oi"].sum()
    band = int(min(max(band, BAND_MIN), BAND_MAX))
    ks = ladder_strikes(oi[oi > 0].index, c, board["gap"], band)
    return dict(strikes=ks, below=sum(k < c for k in ks), above=sum(k > c for k in ks))


def pick_center(strikes, level: Optional[float]) -> Optional[float]:
    ks = sorted(strikes)
    if not ks:
        return None
    if level is None or not np.isfinite(level):
        return ks[len(ks) // 2]
    return min(ks, key=lambda k: (abs(k - level), k))


def bucket_map(strikes, center) -> dict:
    ks = sorted(strikes)
    if not ks:
        return {}
    i = ks.index(pick_center(ks, center))
    return {k: next(n for n, lo, hi in BUCKETS if lo <= abs(j - i) <= hi)
            for j, k in enumerate(ks)}


def drill_strikes(bmap: dict, pick: str, lo=None, hi=None) -> tuple:
    """(strikes shown, strikes added). Best always keeps two strikes beyond the one nearest
    the day's low and high, so the strikes where the index was today are on screen."""
    ks = sorted(k for k, b in bmap.items() if b == pick)
    if pick != "Best" or not ks:
        return ks, []
    ladder, add = sorted(bmap), []
    if lo is not None and np.isfinite(lo):
        i = ladder.index(min(ladder, key=lambda k: (abs(k - lo), k)))
        f = ladder[max(0, i - DRILL_CUSHION)]
        add += [k for k in ladder if f <= k < ks[0]]
    if hi is not None and np.isfinite(hi):
        j = ladder.index(min(ladder, key=lambda k: (abs(k - hi), -k)))
        c = ladder[min(len(ladder) - 1, j + DRILL_CUSHION)]
        add += [k for k in ladder if ks[-1] < k <= c]
    add = sorted(set(add))
    return sorted(set(ks) | set(add)), add


def split_center(ks, center) -> str:
    """'24,000–24,200 · 25,000–25,200 (6)': a bucket away from the money is two runs."""
    f = lambda k: f"{k:,.10g}"                                         # noqa: E731
    part = lambda xs: f(xs[0]) if len(xs) == 1 else f"{f(xs[0])}–{f(xs[-1])}"  # noqa: E731
    ks = sorted(ks)
    if center in ks:
        return f"{part(ks)} ({len(ks)})"
    runs = [x for x in ([k for k in ks if k < center], [k for k in ks if k > center]) if x]
    return " · ".join(part(x) for x in runs) + f" ({len(ks)})"


# ── tables ──────────────────────────────────────────────────────────────────────────────
def _lean_word(c, p) -> str:
    if c is None or p is None or pd.isna(c) or pd.isna(p) or (not c and not p):
        return "—"
    big = max(abs(c), abs(p))
    if abs(c - p) <= 0.10 * big:
        return "⚪ balanced"
    return "🟢 put side heavier" if p > c else "🔴 call side heavier"


def bucket_table(day: pd.DataFrame, bmap: dict, center) -> pd.DataFrame:
    rows = []
    for name, _, _ in BUCKETS:
        ks = sorted(k for k, b in bmap.items() if b == name)
        if not ks:
            continue
        d = day[day["K"].isin(ks)]
        s = d.groupby("side")[["oi", "d_oi", "vol"]].sum(min_count=1)
        g = lambda sd, c: float(s.loc[sd, c]) if sd in s.index else 0.0     # noqa: E731
        co, po, cd, pdl = g("CE", "oi"), g("PE", "oi"), g("CE", "d_oi"), g("PE", "d_oi")
        rows.append({
            "Bucket": name, "Strikes": split_center(ks, center), "Today": _lean_word(cd, pdl),
            "Call OI": co, "Put OI": po,
            "PCR": po / co if co > 0 else np.nan,
            "PCR yesterday": (po - pdl) / (co - cd) if co - cd > 0 else np.nan,
            "Call OI change": cd, "Put OI change": pdl, "Calls − puts": cd - pdl,
            "Call volume": g("CE", "vol"), "Put volume": g("PE", "vol")})
    return pd.DataFrame(rows)


def strike_table(day: pd.DataFrame, ks: list) -> pd.DataFrame:
    """One row per strike (lowest first, like every picture on the page)."""
    look = {(r.K, r.side): r for r in day.itertuples()}
    rows = []
    for K in sorted(ks):
        rec, leans, states = {"K": K}, [], []
        for side, nm in (("CE", "Call"), ("PE", "Put")):
            r = look.get((K, side))
            st = getattr(r, "state", None) if r is not None else None
            ln = int(getattr(r, "lean", 0)) if r is not None else 0
            leans.append(ln)
            states.append(st)
            word = STATE_WORD.get(st, "—")
            if r is not None and r.is_new and st == "Unclear":
                word = "new strike"
            rec[f"{nm} who"] = ("🟢 " if ln > 0 else "🔴 " if ln < 0 else "⚪ ") + word \
                if st else "—"
            for col, src in (("OI", "oi"), ("OI change", "d_oi"), ("premium", "px"),
                             ("premium change", "d_px"), ("volume", "vol")):
                rec[f"{nm} {col}"] = float(getattr(r, src)) if r is not None else np.nan
            v = rec[f"{nm} volume"]
            rec[f"{nm} fresh %"] = 100 * rec[f"{nm} OI change"] / v if v and v > 0 else np.nan
            if side == "CE":
                rec["IV"] = float(r.iv) if r is not None and hasattr(r, "iv") else np.nan
        rec["Calls − puts"] = np.nansum([rec["Call OI change"], -rec["Put OI change"]])
        rec["Strike says"] = strike_verdict(*leans, *states)
        rows.append(rec)
    return pd.DataFrame(rows)


def bull_bear(states: pd.DataFrame) -> pd.DataFrame:
    """Contracts on the bullish and on the bearish side, per session."""
    if states.empty:
        return pd.DataFrame(columns=["trade_date", "bull", "bear", "net"])
    a = states["d_oi"].abs().fillna(0.0)
    g = (pd.DataFrame({"trade_date": states["trade_date"], "bull": a.where(states["lean"] > 0, 0),
                       "bear": a.where(states["lean"] < 0, 0)})
         .groupby("trade_date", as_index=False).sum())
    g["net"] = g["bull"] - g["bear"]
    return g


def day_flow(states: pd.DataFrame) -> pd.DataFrame:
    s = states[states["state"].isin(_NAMED)]
    if s.empty:
        return pd.DataFrame(columns=["K", "side", "word", "v", "signed"])
    s = s.assign(v=s["d_oi"].abs(), signed=s["d_oi"].abs() * s["lean"])
    return s.groupby(["K", "side", "word"], as_index=False)[["v", "signed"]].sum()


def net_driver(states: pd.DataFrame) -> pd.DataFrame:
    """Calls − puts OI change per strike, accumulated over the sessions shown, and who drove
    each step. A rising line is not bullish by itself (call writing raises it too), so the
    colour comes from both sides' leans, the label from the bigger mover."""
    cols = ["K", "trade_date", "level", "step", "dC", "dP", "c_word", "p_word", "lean", "code"]
    if states.empty:
        return pd.DataFrame(columns=cols)
    w = states.pivot_table(index=["K", "trade_date"], columns="side",
                           values=["d_oi", "lean", "word"], aggfunc="first")
    def col(a, b, fill):
        return w[(a, b)] if (a, b) in w else pd.Series(fill, index=w.index)
    dC = col("d_oi", "CE", 0.0).astype(float).fillna(0.0)
    dP = col("d_oi", "PE", 0.0).astype(float).fillna(0.0)
    lC = col("lean", "CE", 0).astype(float).fillna(0)
    lP = col("lean", "PE", 0).astype(float).fillna(0)
    o = pd.DataFrame({"dC": dC, "dP": dP, "step": dC - dP,
                      "c_word": col("word", "CE", "—").fillna("—"),
                      "p_word": col("word", "PE", "—").fillna("—"),
                      "lean": np.sign(lC * dC.abs() + lP * dP.abs()).astype(int)}).reset_index()
    o = o.sort_values(["K", "trade_date"])
    o["level"] = o.groupby("K")["step"].cumsum()
    big_c = o["dC"].abs() >= o["dP"].abs()
    word = o["c_word"].where(big_c, o["p_word"])
    named = word.isin(["Buyers in", "Writers in", "Writers out", "Buyers out"])
    o["code"] = np.where(named, np.where(big_c, "C", "P") + word.map(SHORT_WORD).fillna(""), "")
    o["drv"] = o["dC"].where(big_c, o["dP"])
    return o.reset_index(drop=True)


def max_pain(day: pd.DataFrame) -> float:
    """The strike at which option holders collect least at expiry (every listed strike)."""
    w = _wide(day, "oi").fillna(0.0)
    if w.empty or not (w["CE"].sum() and w["PE"].sum()):
        return np.nan
    K = w.index.to_numpy(dtype="float64")
    d = K[:, None] - K[None, :]                       # settle (rows) minus strike (columns)
    pay = (np.maximum(d, 0) * w["CE"].to_numpy()).sum(1) + \
          (np.maximum(-d, 0) * w["PE"].to_numpy()).sum(1)
    return float(K[pay.argmin()])


def _straddle(day: pd.DataFrame, F: float) -> tuple:
    """(strike, call + put) at the strike nearest F that traded on both sides. The strike must
    be near F, or the 'straddle' is just intrinsic value."""
    w = _wide(day, "px").dropna()
    if w.empty or not np.isfinite(F):
        return np.nan, np.nan
    k = min(w.index, key=lambda x: (abs(x - F), x))
    total = float(w.loc[k, "CE"] + w.loc[k, "PE"])
    # 2% off the money on a dead chain: not an at-the-money straddle
    if abs(k - F) > max(0.02 * F, 0.5 * total):
        return np.nan, np.nan
    return float(k), total


def session_summary(chain: pd.DataFrame, spot: pd.DataFrame, expiry) -> pd.DataFrame:
    """One row per session: spot, the options' own forward, straddle, ATM IV, PCR, max pain."""
    rows = []
    days = sorted(chain["trade_date"].unique()) if not chain.empty else []
    last = days[-1] if days else None
    parts = dict(list(chain.groupby("trade_date"))) if days else {}
    for d in days:
        day = parts[d]
        s = spot.loc[d] if d in spot.index else None
        px = float(s["close"]) if s is not None else np.nan
        F = forward_level(day, px)
        left = int(sum(1 for x in days if x > d)) + sessions_left(last, expiry)
        src = "index"
        if not np.isfinite(px):
            px, src = F, "options"
        elif np.isfinite(F) and abs(px / F - 1) > SPOT_FUT_TOL and left <= 60:
            # not the same underlying series (a renamed index, an adjusted stock)
            px, src = F, "mismatch"
        tot = day.groupby("side")[["oi", "d_oi", "vol"]].sum(min_count=1)
        g = lambda sd, c: float(tot.loc[sd, c]) if sd in tot.index else 0.0  # noqa: E731
        k, sdl = _straddle(day, F if np.isfinite(F) else px)
        co, po, cd, pdl = g("CE", "oi"), g("PE", "oi"), g("CE", "d_oi"), g("PE", "d_oi")
        rows.append(dict(
            trade_date=d, spot=px, spot_src=src,
            open=float(s["open"]) if s is not None and src == "index" else np.nan,
            high=float(s["high"]) if s is not None and src == "index" else np.nan,
            low=float(s["low"]) if s is not None and src == "index" else np.nan,
            prev=float(s["prev"]) if s is not None and src == "index" else np.nan,
            F=F, left=left, atm=k, straddle=sdl, call_oi=co, put_oi=po, d_call=cd, d_put=pdl,
            call_vol=g("CE", "vol"), put_vol=g("PE", "vol"),
            pcr=po / co if co > 0 else np.nan,
            pcr_prev=(po - pdl) / (co - cd) if co - cd > 0 else np.nan,
            max_pain=max_pain(day)))
    return pd.DataFrame(rows)


# ── data access ─────────────────────────────────────────────────────────────────────────
def get_option_universe(trade_date) -> dict:
    """{'index': [...], 'stock': [...]} with open options that day, biggest first for stocks."""
    d = query_dataframe(
        """SELECT instrument, symbol, SUM(open_interest * close_price) AS v, SUM(open_interest) oi
           FROM fno_bhavcopy
           WHERE trade_date = ? AND instrument IN ('OPTIDX', 'OPTSTK') AND expiry_date >= ?
           GROUP BY 1, 2 HAVING SUM(open_interest) > 0""",
        [_as_date(trade_date), _as_date(trade_date)])
    idx = d.loc[d["instrument"] == "OPTIDX", "symbol"].tolist()
    stk = sorted(d.loc[d["instrument"] == "OPTSTK", "symbol"].tolist())
    rank = {s: i for i, s in enumerate(INDEX_ORDER)}
    return {"index": sorted(idx, key=lambda s: (rank.get(s, 99), s)), "stock": stk}


def _expiry_rows(trade_date, symbol: str, instrument: str) -> pd.DataFrame:
    return query_dataframe(
        """SELECT expiry_date, option_type, SUM(open_interest) oi, SUM(chg_in_oi) chg,
                  SUM(contracts) vol, COUNT(DISTINCT strike_price) n
           FROM fno_bhavcopy
           WHERE trade_date = ? AND symbol = ? AND instrument = ? AND expiry_date >= ?
           GROUP BY 1, 2""",
        [_as_date(trade_date), symbol, instrument, _as_date(trade_date)])


def get_expiry_table(trade_date, symbol: str, instrument: str = "OPTIDX") -> pd.DataFrame:
    """Every expiry with open options that day: kind, sessions left, OI in SHARES (expiries
    of one index can carry different lots), PCR, plus the future of that expiry."""
    d = _expiry_rows(trade_date, symbol, instrument)
    if d.empty:
        return pd.DataFrame()
    d["expiry"] = [_as_date(x) for x in d["expiry_date"]]
    kind = classify_expiries(d["expiry"])
    w = d.pivot_table(index="expiry", columns="option_type", values=["oi", "chg", "vol"],
                      aggfunc="sum").fillna(0.0)
    fut = query_dataframe(
        """SELECT expiry_date, close_price, open_interest, chg_in_oi, contracts
           FROM fno_bhavcopy WHERE trade_date = ? AND symbol = ? AND instrument = ?""",
        [_as_date(trade_date), symbol, "FUTIDX" if instrument == "OPTIDX" else "FUTSTK"])
    fut = {_as_date(r.expiry_date): r for r in fut.itertuples()}
    out = []
    for e in w.index:
        g = lambda a, b: float(w.loc[e, (a, b)]) if (a, b) in w else 0.0    # noqa: E731
        co, po = g("oi", "CE"), g("oi", "PE")
        f = fut.get(e)
        out.append(dict(
            expiry=e, kind=kind[e], days=(e - _as_date(trade_date)).days,
            left=sessions_left(trade_date, e), left_known=sessions_known(e),
            call_oi=co, put_oi=po, d_call=g("chg", "CE"), d_put=g("chg", "PE"),
            call_vol=g("vol", "CE"), put_vol=g("vol", "PE"),
            pcr=po / co if co > 0 else np.nan,
            # an untraded future's close is an old price carried forward: no premium from it
            fut=float(f.close_price) if f is not None and f.contracts > 0 else np.nan,
            fut_oi=float(f.open_interest) if f is not None else np.nan,
            fut_chg=float(f.chg_in_oi) if f is not None else np.nan))
    t = pd.DataFrame(out)
    return t[(t["call_oi"] + t["put_oi"]) > 0].sort_values("expiry").reset_index(drop=True)


def _spot_frame(symbol: str, start, end) -> pd.DataFrame:
    """open / high / low / close / prev per session, indexed by day."""
    if symbol in INDEX_NAME:
        d = query_dataframe(
            """SELECT trade_date, open_val o, high_val h, low_val l, close_val c, prev_close p
               FROM index_data WHERE index_name = ? AND trade_date BETWEEN ? AND ?""",
            [INDEX_NAME[symbol], start, end])
    else:
        d = query_dataframe(
            """SELECT trade_date, open_price o, high_price h, low_price l, close_price c,
                      prev_close p
               FROM daily_data WHERE symbol = ? AND trade_date BETWEEN ? AND ?
               ORDER BY trade_date, CASE series WHEN 'EQ' THEN 0 ELSE 1 END""",
            [symbol, start, end])
    cols = ["open", "high", "low", "close", "prev"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.drop_duplicates("trade_date", keep="first")
    d.index = pd.to_datetime(d["trade_date"]).astype("datetime64[ns]")
    d = d[["o", "h", "l", "c", "p"]].astype("float64").sort_index()
    d.columns = cols
    return d[d["close"] > 0]


ADJ_KINDS = ("SPLIT", "BONUS", "DEMERGER", "RIGHTS")
ADJ_JUMP = 0.25           # an open this far from the previous close is a change of unit, not news


def adjustments(start, end, symbol: Optional[str] = None) -> dict:
    """{symbol: last ex-date in (start, end]} of everything that changes a contract's units.

    Splits and bonuses carry a share factor. Demergers and rights do not, and the exchange
    re-issues strikes and lots for them all the same (VEDL 30 Apr 2026: 773.60 -> 271.55;
    UPL's rights: lot 1,300 -> 1,355). TATAMOTORS' demerger is not in corp_actions at all, so
    an opening more than 25% away from the previous close counts too."""
    return {s: max(d) for s, d in adjustment_dates(start, end, symbol).items()}


def adjustment_dates(start, end, symbol: Optional[str] = None) -> dict:
    """{symbol: every such date in (start, end]}, for a reader of many days (each day may only see its own past)."""
    out: dict = {}
    sym = " AND symbol = ?" if symbol else ""
    arg = [symbol] if symbol else []
    marks = ", ".join("?" * len(ADJ_KINDS))
    for sql, par in (
            (f"""SELECT DISTINCT symbol, ex_date d FROM corp_actions WHERE ex_date > ? AND ex_date <= ?
                 AND (kind IN ({marks}) OR ABS(COALESCE(share_factor, 1) - 1) > 0.001){sym}""",
             [start, end, *ADJ_KINDS, *arg]),
            (f"""SELECT DISTINCT symbol, trade_date d FROM daily_data
                 WHERE trade_date > ? AND trade_date <= ? AND series = 'EQ' AND prev_close > 0
                   AND open_price > 0 AND ABS(open_price / prev_close - 1) > {ADJ_JUMP}{sym}""", [start, end, *arg])):
        try:
            d = query_dataframe(sql, par)
        except Exception:                                              # noqa: BLE001
            continue
        for k, v in zip(d["symbol"], d["d"]):
            if pd.notna(v):
                out.setdefault(k, set()).add(_as_date(v))
    return out


def _adjustment_after(symbol: str, start, end) -> Optional[date]:
    """Last change of units in the window: the board starts there."""
    return adjustments(start, end, symbol).get(symbol)


def blank_prev(spot: pd.DataFrame, adj) -> pd.DataFrame:
    """The previous close of the ex-date session is in the old units (the exchange's file does
    not adjust it): no change can be quoted against it."""
    if adj is None or spot.empty:
        return spot
    after = spot.index[spot.index >= _day(adj)]
    if len(after):
        spot = spot.copy()
        spot.loc[after[0], "prev"] = np.nan
    return spot


def contract_lot(raw: pd.DataFrame, fut: Optional[pd.DataFrame] = None) -> Optional[int]:
    """Lot of one expiry from its own rows: today's when enough traded, else its recent
    sessions together. A far month with two trades gave 100 for Nifty's 50.

    Still too thin: its rows TOGETHER with the same expiry's future (`fut`, same expiry only).
    The front month's lot is not this one's when NSE revises lots for the later months:
    on 25 Nov 2026 the new Feb-2027 series took 71,475 for IDEA's 36,125, 625 for
    CHOLAFIN's 300 (174 contracts across six dates). The options' notional turnover gives a
    close estimate; the OI of every strike plus the future picks the exact divisor."""
    last = raw["trade_date"].max()
    today = raw[raw["trade_date"] == last]
    if (today["contracts"] > 0).sum() >= 8:
        return infer_lot(today)
    recent = raw[raw["trade_date"].isin(sorted(raw["trade_date"].unique())[-20:])]
    if (recent["contracts"] > 0).sum() >= 3:
        got = infer_lot(recent)
        # a lot revised mid-contract (ABCAPITAL 3,100 -> 1,550 on 28 Oct 2026): the 20 sessions
        # vote for the old lot; today's own OI must still divide by it, else today's trades decide
        if got and (today["contracts"] > 0).any():
            oi = today["open_interest"][today["open_interest"] > 0].astype("int64")
            if len(oi) and (oi % got == 0).mean() < 0.95:
                now = infer_lot(today)
                if now and (oi % now == 0).mean() > (oi % got == 0).mean():
                    return now
        return got
    if fut is None or fut.empty or not (fut["contracts"] > 0).any():
        return None
    f = fut[pd.to_datetime(fut["trade_date"]).isin(set(recent["trade_date"]))]
    cols = ["strike_price", "close_price", "contracts", "value_lacs", "open_interest"]
    pool = pd.concat([recent[cols], f.assign(strike_price=0.0)[cols]], ignore_index=True)
    return infer_lot(pool) if (pool["contracts"] > 0).any() else None


def _past_expiries(symbol: str, instrument: str, day, n_days: int = 420) -> pd.DataFrame:
    """Expired contracts of this underlying, oldest first: expiry + kind. `trade_date <= day`
    only, so a replayed date sees what was known then."""
    d = query_dataframe(
        """SELECT DISTINCT expiry_date FROM fno_bhavcopy
           WHERE symbol = ? AND instrument = ? AND trade_date = expiry_date
             AND trade_date < ? AND trade_date >= ?""",
        [symbol, instrument, _as_date(day), (_day(day) - pd.Timedelta(days=n_days)).date()])
    if d.empty:
        return pd.DataFrame(columns=["expiry", "kind"])
    ex = sorted({_as_date(x) for x in d["expiry_date"]})
    # the running month is not over: its last expired contract may still be a weekly
    live = _expiry_rows(day, symbol, instrument)
    k = classify_expiries(ex + [_as_date(x) for x in live["expiry_date"]])
    return pd.DataFrame({"expiry": ex, "kind": [k[e] for e in ex]})


def _yardstick(symbol: str, instrument: str, day, kind: str, left: int, gap, past) -> dict:
    """|OI change| of every ladder cell at the SAME sessions-to-expiry in the last 8 expiries
    of the same kind, in shares. OI activity grows toward expiry, so judging a contract only
    against its own past flags every last day."""
    return stage_yards(symbol, instrument, day, kind, [left], gap, past).get(int(left), {})


def stage_yards(symbol: str, instrument: str, day, kind: str, lefts, gap, past=None) -> dict:
    """{left: yardstick} for every sessions-to-expiry in `lefts`, one query for all of them.

    yardstick = {n, dates, expiries, CE, PE, max}: CE / PE = the 90th percentile of |OI change|
    (SHARES) over the 17-strike ladder of the session `left` sessions before each of the last 8
    expiries of the same kind, each session on its own ladder around its own close; NaN under
    ALERT_MIN_CELLS cells. max = {side: the single biggest cell: day, expiry, K, d_oi, a}.
    A stage with fewer than 4 such sessions is left out. Only expiries before `day`; for a
    stock, sessions before a split / bonus / demerger are dropped (another unit)."""
    if past is None:
        past = _past_expiries(symbol, instrument, day)
    ex = [e for e, k in zip(past["expiry"], past["kind"]) if k == kind][-ALERT_EXPIRIES:]
    want = sorted({int(x) for x in lefts if x is not None and np.isfinite(x) and x >= 0})
    if len(ex) < 4 or not want:
        return {}
    cal = query_dataframe(
        """SELECT DISTINCT trade_date FROM fno_bhavcopy WHERE symbol = ? AND instrument = ?
           AND trade_date <= ? AND trade_date >= ? ORDER BY 1""",
        [symbol, instrument, _as_date(day),
         (_day(ex[0]) - pd.Timedelta(days=200 + 2 * max(want))).date()])
    cal = [_as_date(x) for x in cal["trade_date"]]
    pos = {d: i for i, d in enumerate(cal)}
    pairs = {}                                  # (session, expiry) -> sessions left
    for L in want:
        for e in ex:
            if e in pos and pos[e] - L >= 0:
                pairs[(cal[pos[e] - L], e)] = L
    if not pairs:
        return {}
    since = min(p[0] for p in pairs)
    if instrument == "OPTSTK":
        # a split or demerger anywhere back there: those cells are in another unit
        cut = _adjustment_after(symbol, since, day)
        pairs = {p: L for p, L in pairs.items() if cut is None or p[0] >= cut}
        if not pairs:
            return {}
        since = min(p[0] for p in pairs)
    sp = _spot_frame(symbol, since, _as_date(day))
    dates = sorted({p[0] for p in pairs})
    exps = sorted({p[1] for p in pairs})
    raw = query_dataframe(
        f"""SELECT trade_date, expiry_date, strike_price K, option_type side, open_interest oi,
                   chg_in_oi d_oi FROM fno_bhavcopy
            WHERE symbol = ? AND instrument = ?
              AND trade_date IN ({",".join("?" * len(dates))})
              AND expiry_date IN ({",".join("?" * len(exps))})""",
        [symbol, instrument, *dates, *exps])
    if raw.empty:
        return {}
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    raw["expiry_date"] = pd.to_datetime(raw["expiry_date"])
    acc: dict = {}
    for (d, e), g in raw.groupby(["trade_date", "expiry_date"]):
        L = pairs.get((_as_date(d), _as_date(e)))
        if L is None or d not in sp.index:
            continue
        g = g[g["K"].isin(ladder_strikes(g["K"], float(sp.loc[d, "close"]), gap))
              & g["d_oi"].notna()]
        a = acc.setdefault(L, {"n": 0, "dates": [], "expiries": [], "CE": [], "PE": [], "max": {}})
        a["n"] += 1
        a["dates"].append(_as_date(d))
        a["expiries"].append(_as_date(e))
        for sd in ("CE", "PE"):
            h = g[g["side"] == sd]
            v = h["d_oi"].abs().to_numpy(dtype="float64")
            a[sd].append(v)
            if len(v) and v.max() > a["max"].get(sd, {}).get("a", 0.0):
                r = h.iloc[int(v.argmax())]
                a["max"][sd] = dict(day=_as_date(d), expiry=_as_date(e), K=float(r["K"]),
                                    d_oi=float(r["d_oi"]), a=float(v.max()))
    out = {}
    for L, a in acc.items():
        if a["n"] < 4:
            continue
        y = {"n": a["n"], "dates": sorted(a["dates"]), "expiries": sorted(a["expiries"]),
             "max": a["max"]}
        for sd in ("CE", "PE"):
            v = np.concatenate(a[sd]) if a[sd] else np.array([])
            y[sd] = float(np.quantile(v, ALERT_Q)) if len(v) >= ALERT_MIN_CELLS else np.nan
        out[L] = y
    return out


def unusual_cells(day: pd.DataFrame, strikes: list, yard: dict, lot,
                  min_lots: float = 500, core=None) -> pd.DataFrame:
    """Today's cells that dwarf the same day-to-expiry of past expiries. `strikes` are judged;
    the share of OI is always taken of `core` (the 17-strike ladder the yardstick rests on)."""
    cols = ["K", "side", "d_oi", "state", "lean", "ratio", "typical", "share", "is_new"]
    if not yard or day.empty:
        return pd.DataFrame(columns=cols)
    d = day[day["K"].isin(strikes)]
    side_oi = day[day["K"].isin(core if core is not None else strikes)].groupby("side")["oi"].sum()
    out = []
    for r in d.itertuples():
        typ = yard.get(r.side, np.nan)
        typ = typ / float(lot or 1) if np.isfinite(typ) else np.nan
        tot = float(side_oi.get(r.side, 0.0))
        if not np.isfinite(typ) or typ <= 0 or pd.isna(r.d_oi) or tot <= 0:
            continue
        a = abs(r.d_oi)
        if a >= min_lots and a >= ALERT_X * typ and a >= ALERT_MIN_SHARE * tot:
            out.append((r.K, r.side, r.d_oi, r.state, r.lean, a / typ, typ, a / tot, r.is_new))
    return pd.DataFrame(out, columns=cols).sort_values("ratio", ascending=False)


def cycle_records(states: pd.DataFrame, summary: pd.DataFrame, gap, start, day) -> dict:
    """Is today's biggest move on a side bigger than every one since the cycle opened? Each
    session is measured on ITS OWN 17 strikes. {'sessions': n, 'CE': {...}, 'PE': {...}}"""
    sp = summary.set_index("trade_date")["spot"]
    days = [d for d in sorted(states["trade_date"].unique()) if d >= _day(start)]
    best = []
    for d in days:
        g = states[states["trade_date"] == d]
        ks = ladder_strikes(g["K"], float(sp.get(d, np.nan)), gap) \
            if np.isfinite(sp.get(d, np.nan)) else []
        g = g[g["K"].isin(ks) & g["d_oi"].notna()]
        for sd in ("CE", "PE"):
            h = g[g["side"] == sd]
            if len(h):
                r = h.loc[h["d_oi"].abs().idxmax()]
                best.append(dict(day=d, side=sd, K=r["K"], d_oi=r["d_oi"], a=abs(r["d_oi"]),
                                 state=r["state"], lean=int(r["lean"])))
    b = pd.DataFrame(best)
    out = {"sessions": len(days), "start": days[0] if days else None}
    if b.empty:
        return out
    for sd in ("CE", "PE"):
        t = b[(b["side"] == sd) & (b["day"] == _day(day))]
        p = b[(b["side"] == sd) & (b["day"] < _day(day))]
        if len(t) and len(p):
            top = p.loc[p["a"].idxmax()]
            out[sd] = dict(now=t.iloc[0].to_dict(), prev=top.to_dict(),
                           record=bool(t.iloc[0]["a"] > top["a"]), n=int(len(p)))
    return out


# ── every strike-session ranked (the Index F&O page's ranked blocks, one session = one block) ──
RANK_TOP = (5, 10, 20, 50)
RANK_BY = {"x": "most unusual for its stage (×)", "oi": "most contracts"}
RANK_SIDE = {"both": "both", "CE": "calls", "PE": "puts"}
RANK_MIN_LOTS = {"OPTIDX": 100, "OPTSTK": 10}     # smaller changes are never listed
BACK_WITHIN = 3                                    # sessions: 'half of it gone by' must come this soon
_RANK_COLS = ["trade_date", "left", "K", "side", "d_oi", "a", "oi", "state", "lean", "word",
              "ratio", "typical", "share", "px", "px0", "d_px", "iv", "iv0", "d_iv", "ivp", "vol",
              "is_new", "bucket", "center", "spot", "d_spot", "after_gap", "raw_typical"]


def ranked_cells(states: pd.DataFrame, summary: pd.DataFrame, yards: dict, gap, lot, days,
                 by: str = "x", band: int = BAND, min_lots: float = 100, missing=()) -> pd.DataFrame:
    """Every strike-side of every session in `days`, ranked best first.

    Each session is judged on ITS OWN ladder: the `band` strikes either side of its own close
    (never fewer than the 17 the yardstick rests on); the share is of that session's 17-strike
    ladder OI. ratio = |OI change| ÷ the yardstick of its own stage (sessions left, see
    stage_yards), so the same size counts for more far from expiry than on the last day; the
    yardstick is never under `min_lots` (raw_typical keeps the real one). by="x": cells with no yardstick drop out; by="oi": the raw |OI change| (ratio kept, NaN
    allowed). Changes under `min_lots` contracts and cells with no OI change (ex-date) are
    never listed. Ties: the newer session first. `missing` = sessions with no file."""
    if states.empty or summary.empty:
        return pd.DataFrame(columns=_RANK_COLS)
    sm = summary.set_index("trade_date")
    days = [d for d in (_day(x) for x in days) if d in sm.index]
    allday = sorted({*states["trade_date"].unique(), *(_day(m) for m in missing)})
    prev_of = dict(zip(allday[1:], allday[:-1]))
    after_gap = {b for a, b in zip(allday[:-1], allday[1:]) if a in {_day(m) for m in missing}}
    s = states[states["trade_date"].isin(days)].copy()
    if s.empty:
        return pd.DataFrame(columns=_RANK_COLS)
    # the strike's IV one session earlier (the previous SESSION, not the previous row)
    ivs = states[["trade_date", "K", "side", "iv"]].rename(columns={"trade_date": "_p", "iv": "iv0"})
    # astype: a contract's listing day has no previous session, and an all-NaN key is float
    # (the merge then refused: every new month on its first day, 28 Oct 2026)
    s["_p"] = s["trade_date"].map(prev_of).astype("datetime64[ns]")
    s = s.merge(ivs, on=["_p", "K", "side"], how="left").drop(columns="_p")
    s["d_iv"] = s["iv"] - s["iv0"]
    size = float(lot or 1)
    out = []
    for d, g in s.groupby("trade_date"):
        spot = float(sm.at[d, "spot"])
        if not np.isfinite(spot):
            continue
        p = prev_of.get(d)
        d_spot = spot - float(sm.at[p, "spot"]) if p is not None and p in sm.index else np.nan
        listed = g.groupby("K")["oi"].sum()
        listed = listed[listed > 0].index
        core = ladder_strikes(listed, spot, gap)
        judged = ladder_strikes(listed, spot, gap, max(int(band), BAND))
        if not core:
            continue
        center = pick_center(core, spot)
        bmap = bucket_map(judged, center)
        side_oi = g[g["K"].isin(core)].groupby("side")["oi"].sum()
        left = int(sm.at[d, "left"])
        y = yards.get(left) or {}
        c = g[g["K"].isin(judged) & g["d_oi"].notna()].copy()
        c["a"] = c["d_oi"].abs()
        c = c[(c["a"] >= min_lots) & (c["a"] > 0)]
        if c.empty:
            continue
        raw_typ = c["side"].map(lambda sd: (y.get(sd, np.nan) / size) if np.isfinite(y.get(sd, np.nan))
                                and y.get(sd, 0) > 0 else np.nan).astype("float64")
        # a thin contract's usual move can be 2 contracts: x against that is noise, so the
        # yardstick never goes under the listing floor (Fin Nifty's '+138 = 69x', 27 Nov 2026)
        typ = raw_typ.clip(lower=max(float(min_lots), 1.0))
        tot = c["side"].map(side_oi).astype("float64")
        c = c.assign(left=left, typical=typ, raw_typical=raw_typ, ratio=c["a"] / typ,
                     share=c["a"] / tot.where(tot > 0), bucket=c["K"].map(bmap), center=center,
                     spot=spot, d_spot=d_spot, after_gap=d in after_gap)
        out.append(c)
    if not out:
        return pd.DataFrame(columns=_RANK_COLS)
    r = pd.concat(out, ignore_index=True)
    for col in _RANK_COLS:
        if col not in r:
            r[col] = np.nan
    r = r[_RANK_COLS]
    if by == "oi":
        r = r.sort_values(["a", "trade_date"], ascending=[False, False])
    else:
        r = r.dropna(subset=["ratio"]).sort_values(["ratio", "trade_date"], ascending=[False, False])
    return r.reset_index(drop=True)


def taken_back(states: pd.DataFrame, K: float, side: str, d, d_oi: float, upto=None,
               within: int = BACK_WITHIN) -> Optional[dict]:
    """What became of one session's OI change in the sessions after it, up to `upto`.
    {t: first session half of it was gone (within `within` sessions) or None, t0: first session
    all of it was gone or None, left: share still standing at the last session (can be < 0 or
    > 1), d_oi, end: OI that session, now: OI at the last session, tn: that session}. None when
    nothing came after. OI is one net number per strike: this says how much of the CHANGE still
    stands, not whose contracts closed."""
    if not d_oi or not np.isfinite(d_oi):
        return None
    g = states[(states["K"] == K) & (states["side"] == side)].dropna(subset=["oi"])
    g = g.sort_values("trade_date")
    d = _day(d)
    if upto is not None:
        g = g[g["trade_date"] <= _day(upto)]
    a, z = g[g["trade_date"] <= d], g[g["trade_date"] > d]
    if a.empty or z.empty or a["trade_date"].iloc[-1] != d:
        return None
    end = float(a["oi"].iloc[-1])
    left = 1 + (z["oi"] - end) / d_oi
    half = z["trade_date"].iloc[:within][(left.iloc[:within] <= 0.5).to_numpy()]
    full = z["trade_date"][left <= 0]
    return dict(t=half.iloc[0] if len(half) else None, t0=full.iloc[0] if len(full) else None,
                left=float(left.iloc[-1]), d_oi=float(d_oi), end=end,
                now=float(z["oi"].iloc[-1]), tn=z["trade_date"].iloc[-1])


def stage_record(states: pd.DataFrame, summary: pd.DataFrame, yard: dict, gap, lot, day) -> dict:
    """Today's biggest move per side on its 17-strike ladder against the biggest single move
    at the SAME stage (sessions left) of the last 8 expiries (yard['max'], shares → contracts).
    {side: {now: {K, d_oi, a, state, lean}, prev: {day, expiry, K, d_oi, a}, record: bool}}."""
    out: dict = {}
    mx = (yard or {}).get("max") or {}
    if not mx:
        return out
    sm = summary.set_index("trade_date")
    d = _day(day)
    if d not in sm.index or not np.isfinite(sm.at[d, "spot"]):
        return out
    g = states[(states["trade_date"] == d) & states["d_oi"].notna()]
    listed = g.groupby("K")["oi"].sum()
    core = ladder_strikes(listed[listed > 0].index, float(sm.at[d, "spot"]), gap)
    g = g[g["K"].isin(core)]
    size = float(lot or 1)
    for sd in ("CE", "PE"):
        p = mx.get(sd)
        h = g[g["side"] == sd]
        if not p or h.empty:
            continue
        r = h.loc[h["d_oi"].abs().idxmax()]
        prev = {**p, "d_oi": p["d_oi"] / size, "a": p["a"] / size}
        now = dict(K=float(r["K"]), d_oi=float(r["d_oi"]), a=abs(float(r["d_oi"])),
                   state=r["state"], lean=int(r["lean"]))
        out[sd] = dict(now=now, prev=prev, record=bool(now["a"] > prev["a"]))
    return out


def _futures_rows(symbol: str, inst: str, start, day) -> pd.DataFrame:
    return query_dataframe(
        """SELECT trade_date, expiry_date, close_price, open_interest, chg_in_oi, contracts, value_lacs
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = ? AND trade_date BETWEEN ? AND ?""",
        [symbol, "FUTIDX" if inst == "OPTIDX" else "FUTSTK", start, _as_date(day)])


def _front_lot(fut: pd.DataFrame, day) -> Optional[int]:
    """The front future's lot: what a chain too thin to show its own most likely has."""
    if fut is None or fut.empty:
        return None
    d = fut.assign(trade_date=pd.to_datetime(fut["trade_date"]), strike_price=0.0)
    d = d[(d["contracts"] > 0) & (pd.to_datetime(d["expiry_date"]) >= _day(day))]
    if d.empty:
        return None
    d = d[d["expiry_date"] == d["expiry_date"].min()].sort_values("trade_date").tail(5)
    return infer_lot(d)


def _futures(fut: pd.DataFrame, inst: str, lot, sessions=None) -> pd.DataFrame:
    """The futures row over the grids: futures_board's own all-months read, so the two pages
    can never name the same session differently. `lot` must be the FRONT future's lot, as on
    the Futures page: the option expiry's own lot differs after a revision (BHEL Jan-2027
    1,250 vs 2,625: the row showed futures OI 2.1x too big, and its 10-lot quiet floor moved)."""
    from src.analytics import futures_board as fb
    m = fb.prepare_months(fut, lot, sessions)
    return fb.session_states(m, pd.DataFrame(columns=["open", "high", "low", "close", "prev"]), inst)


def get_board(trade_date, symbol: str, expiry, gap: Optional[float] = None) -> dict:
    """Everything the page draws for one contract as of one session. {} when there is none.

    `gap` None = automatic."""
    day, exp = _as_date(trade_date), _as_date(expiry)
    inst = "OPTIDX" if symbol in INDEX_NAME else "OPTSTK"
    if inst == "OPTSTK":                       # an index NSE adds later must still work
        chk = query_dataframe("""SELECT COUNT(*) n FROM fno_bhavcopy WHERE trade_date = ?
                                 AND symbol = ? AND instrument = 'OPTIDX'""", [day, symbol])
        if not chk.empty and int(chk["n"].iloc[0] or 0) > 0:
            inst = "OPTIDX"
    start = (_day(day) - pd.Timedelta(days=LOOKBACK_DAYS)).date()
    adj = _adjustment_after(symbol, start, day) if inst == "OPTSTK" else None
    raw = query_dataframe(
        """SELECT trade_date, strike_price, option_type, close_price, high_price, low_price,
                  contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy
           WHERE symbol = ? AND instrument = ? AND expiry_date = ?
             AND trade_date >= ? AND trade_date <= ?""",
        [symbol, inst, exp, max(start, adj) if adj else start, day])
    if raw.empty:
        return {}
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    today = raw[raw["trade_date"] == _day(day)]
    if today.empty or not (today["open_interest"].sum() > 0):
        return {}
    cal = query_dataframe("""SELECT DISTINCT trade_date FROM index_data
                             WHERE index_name = 'Nifty 50' AND trade_date BETWEEN ? AND ?""",
                          [start, day])
    sessions = list(pd.to_datetime(cal["trade_date"])) if not cal.empty else None
    fut = _futures_rows(symbol, inst, max(start, adj) if adj else start, day)
    same = fut[pd.to_datetime(fut["expiry_date"]) == _day(exp)] if not fut.empty else fut
    lot = contract_lot(raw, same) or _front_lot(fut, day) or infer_lot(today)
    chain = prepare_chain(raw, lot, sessions)
    if adj:      # the ex-date session compares two units: no change, no word
        first = chain["trade_date"] == chain["trade_date"].min()
        chain.loc[first, ["d_oi", "d_px"]] = np.nan
        chain.loc[first, "is_new"] = False
    spot = blank_prev(_spot_frame(symbol, start, day), adj)
    summary = session_summary(chain, spot, exp)
    F = dict(zip(summary["trade_date"], summary["F"]))
    T = {d: (n / TRADING_YEAR if n > 0 else np.nan)
         for d, n in zip(summary["trade_date"], summary["left"])}
    chain = add_iv(chain, F, T)
    iv_atm = chain.merge(summary[["trade_date", "atm"]], left_on=["trade_date", "K"],
                         right_on=["trade_date", "atm"])
    summary["atm_iv"] = summary["trade_date"].map(
        iv_atm.drop_duplicates("trade_date").set_index("trade_date")["iv"])
    now = summary.iloc[-1]
    live = chain[(chain["trade_date"] == _day(day))]
    has_oi = live.groupby("K")["oi"].sum()
    ks = has_oi[has_oi > 0].index.tolist()
    step = listed_step(live["K"], now["spot"], inst == "OPTIDX")
    choices = gap_choices(step, symbol)
    auto = auto_gap(choices, step, now["spot"], now["straddle"], symbol)
    g = float(gap) if gap else auto
    # no level at all (no stored close, no strike traded on both sides): the middle of the chain,
    # not its 17 lowest strikes
    ladder = ladder_strikes(ks, float(now["spot"]) if np.isfinite(now["spot"])
                            else float(np.median(ks)) if ks else 0.0, g)
    past = _past_expiries(symbol, inst, day)
    kinds = classify_expiries([*(_as_date(x) for x in _expiry_rows(day, symbol, inst)["expiry_date"]),
                               *past["expiry"]])
    kind = kinds.get(exp, "monthly")
    prev_exp = past["expiry"].iloc[-1] if kind == "weekly" and len(past) else (
        past.loc[past["kind"] == "monthly", "expiry"].iloc[-1]
        if (past["kind"] == "monthly").any() else None)
    all_days = sorted(chain["trade_date"].unique())
    cycle_start = next((d for d in all_days if prev_exp is None or d > _day(prev_exp)), all_days[0])
    miss = [d for d in (sessions or []) if all_days[0] <= d <= _day(day) and d not in set(all_days)]
    # sessions-left for the yardstick: the calendar count, as the past dates are counted on
    yard = {} if adj else _yardstick(symbol, inst, day, kind, int(now["left"]), g, past)
    return dict(
        symbol=symbol, inst=inst, day=day, expiry=exp, kind=kind, lot=lot, chain=chain,
        summary=summary, gap=g, auto_gap=auto, gaps=choices, step=step, ladder=ladder,
        center=pick_center(ladder, now["spot"]),
        off_money=bool(ladder) and np.isfinite(now["spot"]) and abs(
            pick_center(ladder, now["spot"]) - now["spot"]) > max(g or 0, 0.004 * now["spot"]),
        prev_expiry=prev_exp, cycle_start=cycle_start,
        missing=miss, yard=yard, adjusted=adj, futures=_futures(fut, inst, _front_lot(fut, day) or lot, sessions),
        known=sessions_known(exp))


def headline(board: dict, states: pd.DataFrame) -> dict:
    """The numbers behind the plain-words box. `states` = apply_states(board['chain'])."""
    s = board["summary"]
    now = s.iloc[-1]
    prev = s.iloc[-2] if len(s) > 1 else None
    d = states[(states["trade_date"] == _day(board["day"])) & states["K"].isin(board["ladder"])]
    ce, pe = d[d["side"] == "CE"], d[d["side"] == "PE"]
    px = float(now["spot"])
    up = ce[(ce["K"] >= px) & (ce["oi"] > 0)]
    dn = pe[(pe["K"] <= px) & (pe["oi"] > 0)]
    wall = lambda x: x.loc[x["oi"].idxmax()].to_dict() if len(x) else None      # noqa: E731
    bb = bull_bear(d)
    move = float(now["straddle"]) if np.isfinite(now["straddle"]) else np.nan
    # the straddle is centred on the level the options price, not on the index close
    mid = float(now["F"]) if np.isfinite(now["F"]) else px
    share = float(d["oi"].sum() / (now["call_oi"] + now["put_oi"])) \
        if now["call_oi"] + now["put_oi"] > 0 else np.nan
    return dict(
        spot=px, prev=float(now["prev"]), src=now["spot_src"], F=float(now["F"]), move=move,
        lo=mid - move, hi=mid + move, move_pct=100 * move / px if px else np.nan,
        call_wall=wall(up), put_wall=wall(dn), max_pain=float(now["max_pain"]),
        pcr=float(now["pcr"]), pcr_prev=float(now["pcr_prev"]), iv=float(now["atm_iv"]),
        iv_prev=float(prev["atm_iv"]) if prev is not None else np.nan, left=int(now["left"]),
        bull=float(bb["bull"].sum()), bear=float(bb["bear"].sum()), share=share,
        d_call=float(now["d_call"]), d_put=float(now["d_put"]),
        unclear=float(d.loc[d["state"] == "Unclear", "d_oi"].abs().sum()))


# ── stock scanner ───────────────────────────────────────────────────────────────────────
def get_stock_option_scan(trade_date) -> pd.DataFrame:
    """One row per F&O stock, its nearest option expiry with at least one session left."""
    day = _as_date(trade_date)
    ex = query_dataframe(
        """SELECT DISTINCT expiry_date FROM fno_bhavcopy WHERE trade_date = ?
           AND instrument = 'OPTSTK' AND expiry_date >= ? ORDER BY 1 LIMIT 2""", [day, day])
    if ex.empty:
        return pd.DataFrame()
    ex = [_as_date(x) for x in ex["expiry_date"]]
    exp = ex[1] if ex[0] == day and len(ex) > 1 else ex[0]
    prev = query_dataframe("SELECT MAX(trade_date) m FROM fno_bhavcopy WHERE trade_date < ?", [day])
    p = prev["m"].iloc[0]
    d = query_dataframe(
        """SELECT symbol, trade_date, strike_price K, option_type side, close_price px, contracts vol,
                  open_interest oi, chg_in_oi chg
           FROM fno_bhavcopy WHERE instrument = 'OPTSTK' AND expiry_date = ?
             AND trade_date IN (?, ?)""", [exp, day, _as_date(p) if pd.notna(p) else day])
    if d.empty:
        return pd.DataFrame()
    d["trade_date"] = pd.to_datetime(d["trade_date"])
    t = d[d["trade_date"] == _day(day)]
    y = d[d["trade_date"] != _day(day)][["symbol", "K", "side", "px", "vol"]]
    m = t.merge(y, on=["symbol", "K", "side"], how="left", suffixes=("", "0"))
    m["d_px"] = (m["px"] - m["px0"]).where((m["vol"] > 0) & (m["vol0"] > 0))
    # an untraded strike's close is an old price carried forward (trap 3): it must not reach the
    # forward or the straddle (COROMANDEL 4 Dec 2026: expected move 15.2% from stale quotes, 6.3% real)
    m["px"] = m["px"].where((m["vol"] > 0) & (m["px"] > 0))
    m = m.rename(columns={"chg": "d_oi"})
    for c in ("oi", "d_oi", "px", "vol"):
        m[c] = m[c].astype("float64")
    m = apply_states(m)
    spot = query_dataframe(
        """SELECT symbol, close_price c, prev_close p FROM daily_data WHERE trade_date = ?
           ORDER BY symbol, CASE series WHEN 'EQ' THEN 0 ELSE 1 END""", [day])
    spot = spot.drop_duplicates("symbol").set_index("symbol")
    # ten earlier sessions of total |OI change| in this contract: today's against its own normal
    h = query_dataframe(
        """WITH d AS (SELECT DISTINCT trade_date FROM fno_bhavcopy WHERE trade_date < ?
                      ORDER BY 1 DESC LIMIT 10)
           SELECT symbol, trade_date, SUM(ABS(chg_in_oi)) a FROM fno_bhavcopy
           WHERE instrument = 'OPTSTK' AND expiry_date = ? AND trade_date IN (SELECT trade_date FROM d)
           GROUP BY 1, 2""", [day, exp])
    norm = h.groupby("symbol")["a"].median() if not h.empty else pd.Series(dtype=float)
    sec = query_dataframe("SELECT symbol, sector FROM v_sector_master", [])
    sec = dict(zip(sec["symbol"], sec["sector"]))
    ca = adjustments((_day(day) - pd.Timedelta(days=21)).date(), day)
    prev_day = _as_date(p) if pd.notna(p) else day
    left = sessions_left(day, exp)
    out = []
    for sym, g in m.groupby("symbol"):
        s = spot.loc[sym] if sym in spot.index else None
        px = float(s["c"]) if s is not None else np.nan
        F = forward_level(g, px)
        note = ""
        if not np.isfinite(px):
            px, note = F, "spot from options"
        elif np.isfinite(F) and abs(px / F - 1) > SPOT_FUT_TOL:
            note = "⚠ strikes and spot disagree"
        if not np.isfinite(px):
            continue
        ce, pe = g[g["side"] == "CE"], g[g["side"] == "PE"]
        co, po, cd, pdl = ce["oi"].sum(), pe["oi"].sum(), ce["d_oi"].sum(), pe["d_oi"].sum()
        if co + po <= 0:
            continue
        adj = ca.get(sym)
        if adj is not None:
            note = f"split / bonus / demerger {adj:%d %b}"
            if adj > prev_day:                     # ex-date today: no change compares
                g = g.assign(d_oi=np.nan, lean=0)
                cd = pdl = np.nan
        a = g["d_oi"].abs()
        bull, bear = float(a[g["lean"] > 0].sum()), float(a[g["lean"] < 0].sum())
        up, dn = ce[(ce["K"] >= px) & (ce["oi"] > 0)], pe[(pe["K"] <= px) & (pe["oi"] > 0)]
        k, sdl = _straddle(g, F if np.isfinite(F) else px)
        n = float(norm.get(sym, np.nan)) if adj is None else np.nan
        out.append({
            "Symbol": sym, "Sector": sec.get(sym, "—"), "Close": px,
            "Day %": 100 * (px / s["p"] - 1) if s is not None and s["p"] > 0
            and not (adj is not None and adj > prev_day) and not note.startswith(("spot", "⚠")) else np.nan,
            "Expected move %": 100 * sdl / px if np.isfinite(sdl) else np.nan,
            "OI ₹ Cr": (co + po) * px / 1e7,
            "Call OI change %": 100 * cd / (co - cd) if co - cd > 0 else np.nan,
            "Put OI change %": 100 * pdl / (po - pdl) if po - pdl > 0 else np.nan,
            "PCR": po / co if co > 0 else np.nan,
            "PCR yesterday": (po - pdl) / (co - cd) if co - cd > 0 else np.nan,
            "Activity ×": float(a.sum()) / n if np.isfinite(n) and n > 0 else np.nan,
            "Bullish share %": 100 * bull / (bull + bear) if bull + bear > 0 else np.nan,
            "Call wall": float(up.loc[up["oi"].idxmax(), "K"]) if len(up) else np.nan,
            "Put wall": float(dn.loc[dn["oi"].idxmax(), "K"]) if len(dn) else np.nan,
            "Max pain": max_pain(g), "Volume": float(g["vol"].sum()), "Note": note})
    r = pd.DataFrame(out)
    if r.empty:
        return r
    r = r.sort_values("OI ₹ Cr", ascending=False).reset_index(drop=True)
    r.attrs.update(expiry=exp, left=left)
    return r
