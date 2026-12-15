"""
Futures board: who did what in index and stock futures, one column per session.

Sibling of options_board (same words, same layout). Traps it exists to avoid, each found on
the old Futures Analysis page (1 Dec 2026):

1. `settle_price` (yesterday's close, or worse: see options_board) was drawn as TODAY's price
   curve and used for the carry. Prices here are today's close of months that traded today.
2. The near month alone makes the monthly ROLL look like unwinding before expiry and like a
   surge after it. Build-up is judged on ALL months together; a contract that expires leaves
   both sides of the comparison, so nothing jumps when it dies.
3. "Monthly = last such weekday" dropped the 23 Nov 2026 near future (holiday-moved). Every
   listed index / stock future is monthly: no weekday rule is needed.
4. OI is in shares, volume in lots. Everything leaves here in contracts.
5. "OI build-up history" plotted traded VALUE. It is OI here.
6. Basis against the index close mixes two clocks: since 3 Aug 2026 the index close is an
   auction price. Carry is measured between two futures months, which trade together.
7. A split / bonus changes the units of price and OI: history starts at the ex-date.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob
from src.data.repository import query_dataframe

__all__ = ["get_futures_universe", "get_futures_board", "get_stock_futures_scan", "prepare_months",
           "totals", "months_today", "roll_curve", "cycle_read", "oi_rank", "state_of"]

LOOKBACK_DAYS = 140
ROLL_SESSIONS = 5         # this close to expiry, near-out with next-in is the roll
OI_FLOOR = 0.005          # total OI change under 0.5% = quiet
MIN_LOTS = 10             # ... and never under 10 contracts (a 12-contract month 'builds' on 1)
PX_FLOOR = 0.0005         # price change under 0.05% = the side cannot be told
RANK_N, RANK_MIN, RANK_HOT = 60, 30, 0.95
ROLL_EXPIRIES = 8

# Index, expiry day: positions settle at the bell, so holders open the next month WITHOUT closing
# the old one and the two are counted together. Measured 2022-26, 59 expiries: total OI 'rose'
# on 92% of them (median +7.7% Nifty, +4.3% Bank) against 60% on other days. Not a view.
SETTLE = "Roll"
CYCLES = 8

_LEAN = {"Long build-up": 1, "Short covering": 1, "Short build-up": -1, "Long unwinding": -1}


def state_of(d_px, d_oi, px, oi) -> str:
    """Price x OI. Quiet first (no position change worth naming), then a flat price."""
    if any(v is None or pd.isna(v) for v in (d_oi, oi)) or max(oi, oi - d_oi) <= 0:
        return "Unclear"
    if abs(d_oi) < max(OI_FLOOR * max(oi, oi - d_oi), MIN_LOTS):
        return "Quiet"
    if any(v is None or pd.isna(v) for v in (d_px, px)) or px <= 0 or abs(d_px) < PX_FLOOR * px:
        return "Unclear"
    if d_oi > 0:
        return "Long build-up" if d_px > 0 else "Short build-up"
    return "Short covering" if d_px > 0 else "Long unwinding"


def lean_of(state: str) -> int:
    return _LEAN.get(state, 0)


def _inst(symbol: str, day) -> str:
    if symbol in ob.INDEX_NAME:
        return "FUTIDX"
    d = query_dataframe("""SELECT COUNT(*) n FROM fno_bhavcopy WHERE trade_date = ? AND symbol = ?
                           AND instrument = 'FUTIDX'""", [ob._as_date(day), symbol])
    return "FUTIDX" if not d.empty and int(d["n"].iloc[0] or 0) else "FUTSTK"


def prepare_months(raw: pd.DataFrame, lot: Optional[int], sessions=None) -> pd.DataFrame:
    """Long frame, one row per session x month, OI and volume in contracts.

    d_oi compares the month with its own previous session; a month listed today counts all its
    OI as new. d_px needs a trade on both days."""
    cols = ["trade_date", "expiry", "px", "d_px", "vol", "oi", "d_oi", "open", "high", "low", "ohlc_ok"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    r = raw.copy()
    for c in ("trade_date", "expiry_date"):
        r[c] = pd.to_datetime(r[c]).astype("datetime64[ns]")
    for c in ("close_price", "contracts", "open_interest", "chg_in_oi"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    r = r[r["expiry_date"] >= r["trade_date"]]
    r = r.drop_duplicates(["trade_date", "expiry_date"], keep="last")
    r = r.sort_values(["expiry_date", "trade_date"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted({*pd.to_datetime(sessions if sessions is not None else []),
                                    *r["trade_date"]})).astype("datetime64[ns]")
    before = pd.Series(days, index=days).shift()
    g = r.groupby("expiry_date", sort=False)
    prev_day = r["trade_date"].map(before)
    adj = g["trade_date"].shift().notna() & (g["trade_date"].shift() == prev_day)
    size = float(lot or 1)
    vol = r["contracts"].fillna(0.0)
    px = r["close_price"].where((vol > 0) & (r["close_price"] > 0))
    px0 = g["close_price"].shift().where(adj & (g["contracts"].shift() > 0)
                                         & (g["close_price"].shift() > 0))
    d_oi = (r["open_interest"] - g["open_interest"].shift()).where(adj, r["chg_in_oi"])
    # the window's first session has nothing to compare with
    d_oi = d_oi.where(r["trade_date"] > r["trade_date"].min())
    out = pd.DataFrame({"trade_date": r["trade_date"], "expiry": r["expiry_date"], "px": px,
                        "d_px": px - px0, "vol": vol, "oi": r["open_interest"].fillna(0.0) / size,
                        "d_oi": d_oi / size})
    return out.join(session_ohlc(r, px))


def session_ohlc(r: pd.DataFrame, px: pd.Series) -> pd.DataFrame:
    """The exchange's own open / high / low of each traded session (NaN when the month did not
    trade, the file has no such column, or the three do not bracket the close: an old-format
    file writes 0). ohlc_ok says the whole candle is real; otherwise draw the close alone."""
    cols = {"open_price": "open", "high_price": "high", "low_price": "low"}
    o = pd.DataFrame({v: pd.to_numeric(r[k], errors="coerce").astype("float64") if k in r else np.nan
                      for k, v in cols.items()}, index=r.index)
    tol = px.abs() * 1e-6
    ok = (px.notna() & (o["open"] > 0) & (o["high"] > 0) & (o["low"] > 0)
          & (o["high"] + tol >= np.maximum(o["open"], px)) & (o["low"] - tol <= np.minimum(o["open"], px)))
    o = o.where(ok)
    o["ohlc_ok"] = ok.astype(bool)
    return o


def _carry(m: pd.DataFrame) -> tuple:
    """(points, % a year) between the two nearest months that traded and do not expire today."""
    t = m[(m["expiry"] > m["trade_date"]) & m["px"].notna()].sort_values("expiry")
    if len(t) < 2:
        return np.nan, np.nan
    a, b = t.iloc[0], t.iloc[1]
    days = (b["expiry"] - a["expiry"]).days
    return float(b["px"] - a["px"]), float((b["px"] / a["px"] - 1) * 36500 / days)


def totals(months: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """One row per session, all months together. The price is the nearest month that does not
    expire that day, so price and its change always belong to one contract."""
    out = []
    for d, m in months.groupby("trade_date"):
        live = m[m["expiry"] > d].sort_values("expiry")
        n = (live if len(live) else m.sort_values("expiry")).iloc[0]
        s = spot.loc[d] if d in spot.index else None
        pts, ann = _carry(m)
        oi, near_all = float(m["oi"].sum()), m.sort_values("expiry").iloc[0]
        sp = float(s["close"]) if s is not None else np.nan
        days = (n["expiry"] - d).days
        basis = float(n["px"]) - sp
        ok = np.isfinite(basis) and abs(basis) < ob.SPOT_FUT_TOL * sp
        d_oi = float(m["d_oi"].sum()) if m["d_oi"].notna().any() else np.nan
        out.append(dict(
            trade_date=d, spot=sp, spot_ok=ok or not np.isfinite(basis),
            open=float(s["open"]) if s is not None else np.nan,
            high=float(s["high"]) if s is not None else np.nan,
            low=float(s["low"]) if s is not None else np.nan,
            prev=float(s["prev"]) if s is not None else np.nan,
            expiry=n["expiry"], px=float(n["px"]), d_px=float(n["d_px"]), oi=oi, d_oi=d_oi,
            vol=float(m["vol"].sum()), carry_pts=pts, carry=ann,
            basis=basis if ok else np.nan,
            basis_ann=basis / sp * 36500 / days if ok and days >= 5 else np.nan,
            first_expiry=near_all["expiry"],
            rolled=1 - float(near_all["oi"]) / oi if oi > 0 else np.nan))
    h = pd.DataFrame(out)
    if h.empty:
        return h
    h["state"] = [state_of(a, b, c, e) for a, b, c, e in zip(h["d_px"], h["d_oi"], h["px"], h["oi"])]
    h["lean"] = h["state"].map(_LEAN).fillna(0).astype(int)
    h["d_oi_pct"] = 100 * h["d_oi"] / (h["oi"] - h["d_oi"]).where(lambda x: x > 0)
    return h


def session_states(months: pd.DataFrame, spot: pd.DataFrame, inst: str) -> pd.DataFrame:
    """totals() plus the expiry-day rule: an index's settlement session has no word."""
    h = totals(months, spot)
    if h.empty:
        return pd.DataFrame(columns=["trade_date", "state", "lean", "d_px", "d_oi", "oi", "is_expiry"])
    h["is_expiry"] = h["first_expiry"] == h["trade_date"]
    k = h["is_expiry"] & (inst in ("FUTIDX", "OPTIDX"))
    h.loc[k, "state"], h.loc[k, "lean"] = SETTLE, 0
    return h


def months_today(months: pd.DataFrame, day, spot, symbol_left=ob.sessions_left) -> pd.DataFrame:
    """One row per listed month on `day`: price, change, basis, OI, share, who."""
    m = months[months["trade_date"] == ob._day(day)].sort_values("expiry").reset_index(drop=True)
    if m.empty:
        return m
    m["left"] = [symbol_left(day, e) for e in m["expiry"]]
    m["share"] = m["oi"] / m["oi"].sum() if m["oi"].sum() > 0 else np.nan
    m["d_px_pct"] = 100 * m["d_px"] / (m["px"] - m["d_px"])
    b = m["px"] - (spot if spot is not None else np.nan)
    m["basis"] = b.where(b.abs() < ob.SPOT_FUT_TOL * (spot or np.nan))
    m["state"] = [state_of(a, c, e, f) for a, c, e, f in zip(m["d_px"], m["d_oi"], m["px"], m["oi"])]
    # the roll: near month emptying while the next fills, in the last sessions before expiry
    if len(m) > 1 and m["left"].iloc[0] <= ROLL_SESSIONS:
        a, c = m["d_oi"].iloc[0], m["d_oi"].iloc[1]
        if a < 0 < c:
            m.loc[[0, 1], "state"] = "Roll"
    m["lean"] = m["state"].map(_LEAN).fillna(0).astype(int)
    return m


def month_states(months: pd.DataFrame, days, n: int = 3) -> pd.DataFrame:
    """months_today for every session shown, nearest `n` months each, keyed by expiry."""
    cal = sorted(months["trade_date"].unique())
    parts = []
    for d in days:
        def left(_, e, d=d):
            later = [x for x in cal if d < x <= e]
            return len(later) if cal and e <= cal[-1] else len([x for x in cal if x > d]) + \
                ob.sessions_left(cal[-1], e)
        m = months_today(months, d, None, left)
        if len(m):
            parts.append(m[m["expiry"] >= d].head(n).assign(rank=range(min(n, len(m)))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def contract_path(months: pd.DataFrame, days, expiry, states: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One contract session by session over `days`, for the price-action candles.

    OI candle: open = the previous session's OI (oi - d_oi), close = this session's; no wicks,
    the file has one OI figure a session. `up` = OI added (drawn filled). Price candle: the
    exchange's open / high / low / close when the month traded (ohlc_ok), else nothing. The word
    is the grid's for this month that session (month_states, roll included), so a candle's
    colour never disagrees with the 'near' / 'next' cell above it."""
    e = ob._day(expiry)
    keep = [ob._day(d) for d in days]
    m = months[(months["expiry"] == e) & months["trade_date"].isin(keep)].sort_values("trade_date").copy()
    if m.empty:
        return m.assign(oi0=[], state=[], lean=[], up=[], move=[])
    if "ohlc_ok" not in m:                   # a frame built without the file's open / high / low
        m = m.drop(columns=["open", "high", "low"], errors="ignore").join(session_ohlc(m, m["px"]))
    st_ = (states if states is not None else month_states(months, keep, n=10))
    st_ = st_[st_["expiry"] == e][["trade_date", "state"]] if len(st_) else pd.DataFrame(columns=["trade_date", "state"])
    m = m.merge(st_, on="trade_date", how="left")
    m["state"] = m["state"].fillna("Unclear")
    m["lean"] = m["state"].map(_LEAN).fillna(0).astype(int)
    m["oi0"] = m["oi"] - m["d_oi"]
    m["up"] = m["d_oi"] > 0
    m["move"] = 100 * m["d_px"] / (m["px"] - m["d_px"])
    return m.reset_index(drop=True)


def all_months_path(months: pd.DataFrame, hist: pd.DataFrame, days) -> pd.DataFrame:
    """All months together, session by session, as change since the window began — the
    roll-free view (a position moved from the near month to the next is −1 and +1 here, so the
    per-contract 'ramp' of a new month is not in it).

    level = total OI − total OI at the close before the window. Candle: open = level − the
    session's own change (the grid's ALL MONTHS d_oi), close = level. gap = open − the previous
    close: positions that left WITHOUT a session's trading — a month that settled at expiry
    (its OI just vanishes from the next file) — drawn apart, never as unwinding.
    Price: the nearest month that does not expire that day (the grid's), with the file's
    open / high / low; `switch` marks the session the price moves to the next contract."""
    keep = [ob._day(d) for d in days]
    h = hist[hist["trade_date"].isin(keep)].sort_values("trade_date").reset_index(drop=True)
    if h.empty:
        return h
    tot = months.groupby("trade_date")["oi"].sum().sort_index()
    before = tot[tot.index < h["trade_date"].iloc[0]]
    first = h.iloc[0]
    base = float(before.iloc[-1]) if len(before) else float(first["oi"] - (first["d_oi"] if np.isfinite(first["d_oi"]) else 0.0))
    out = h[["trade_date", "state", "lean", "oi", "d_oi", "px", "d_px", "expiry", "vol", "is_expiry"]].copy()
    out["level"] = out["oi"] - base
    out["level0"] = out["level"] - out["d_oi"].fillna(0.0)
    out["gap"] = out["level0"] - out["level"].shift().fillna(0.0)
    out["has"] = out["d_oi"].notna()
    out["up"] = out["d_oi"] > 0
    out["move"] = 100 * out["d_px"] / (out["px"] - out["d_px"])
    near = months.merge(out[["trade_date", "expiry"]], on=["trade_date", "expiry"])
    cols = [c for c in ("open", "high", "low", "ohlc_ok") if c in near]
    out = out.merge(near[["trade_date", *cols]], on="trade_date", how="left") if cols else out
    for c in ("open", "high", "low"):
        if c not in out:
            out[c] = np.nan
    out["ohlc_ok"] = out.get("ohlc_ok", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    out["switch"] = out["expiry"].ne(out["expiry"].shift()) & out.index.to_series().gt(0)
    return out


# ── a contract's life, for the hover (eqbtst Index F&O futures tooltip, one session = one candle) ──
LEAD_MONTHS = 1          # the build-up window opens this long before the contract's own cycle (eqbtst)
ROLL_N = 5               # the previous contract's last sessions: OI there is partly moved over


def life_word(d_oi, oi_ref, d_px, px0) -> str:
    """What a stretch's OI + underlying move usually means (eqbtst _life_word): 'OI flat' under 1%
    of the OI, 'underlying flat' under 0.3%; else the four price x OI words."""
    if px0 is None or not px0 or pd.isna(d_px) or pd.isna(d_oi) or pd.isna(px0):
        return ""
    if abs(d_oi) < 0.01 * max(float(oi_ref) if pd.notna(oi_ref) else 0.0, 1.0):
        return "OI flat"
    if abs(d_px) < 0.003 * abs(px0):
        return "OI " + ("added" if d_oi > 0 else "cut") + ", price flat"
    return ("long build-up" if d_oi > 0 and d_px > 0 else "short build-up" if d_oi > 0 else
            "short covering" if d_px > 0 else "long unwinding")


def move_text(now, base, pts: bool = True) -> str:
    """'+123.4 pts (+0.48%)' (an index) / '+₹12.40 (+1.21%)' (a stock) / '—'."""
    if now is None or base is None or pd.isna(now) or pd.isna(base) or not base:
        return "—"
    v = float(now) - float(base)
    s = "+" if v >= 0 else "−"
    body = f"{abs(v):,.1f} pts" if pts else f"₹{abs(v):,.2f}"
    return f"{s}{body} ({s}{abs(v / float(base)):.2%})"


def _sg(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v):+,.0f}".replace("-", "−")


def contract_life(every: pd.DataFrame, spot: pd.Series, expiry, lot_ratio: float = 1.0,
                  since=None) -> Optional[dict]:
    """One futures contract's archived life: its sessions, its OI at each close (in its OWN lot:
    the front-lot contracts x lot_ratio), the underlying's close each session and the close before
    the first one, the previous contract's expiry (its roll), and whether the first session is
    the real listing (OI from 0) or only where the archive / a split cut it. `since` = a split's
    ex-date (earlier sessions are in other units)."""
    e = ob._day(expiry)
    m = every[every["expiry"] == e].sort_values("trade_date")
    if since is not None:
        m = m[m["trade_date"] >= ob._day(since)]
    if m.empty:
        return None
    dates = list(m["trade_date"])
    first_all = every["trade_date"].min()
    sp = spot.sort_index() if spot is not None else pd.Series(dtype=float)
    pre = sp[sp.index < dates[0]]
    # the contract just before this one, expired or not (eqbtst: Feb-2027 seen on 14 Dec -> Jan 25):
    # its cycle start is where this one's build-up window is measured from
    prev = [x for x in every["expiry"].unique() if x < e]
    # listed = OI came from 0: its first session is after the archive's (and any split's) first
    cut = dates[0] <= first_all or (since is not None and dates[0] <= ob._day(since))
    return dict(dates=dates, oi=(m["oi"].astype(float) * float(lot_ratio)).tolist(),
                px=sp.reindex(dates).astype(float).tolist(),
                base_px=float(pre.iloc[-1]) if len(pre) else None,
                prev_e=max(prev) if prev else None, listed=not cut)


def window_start(life: dict):
    """The build-up window: the previous contract's expiry − LEAD_MONTHS (29 Dec 2026: 24 Oct);
    no previous contract in the archive: the first session."""
    pe = life.get("prev_e")
    if pe is None:
        return life["dates"][0]
    return ob._day(pd.Timestamp(pe) - pd.DateOffset(months=LEAD_MONTHS))


def life_runs(dates: list, oi: list, px: list, s0: int, i1: int, oi_before, px_before,
              roll: frozenset = frozenset(), roll_lab: str = "", pts: bool = True,
              ref: Optional[list] = None) -> list:
    """Sessions s0..i1 in three equal runs (eqbtst fut_thirds): [(date range, line)] x 3,
    'Fri 24 Oct – Mon 10 Nov · 12 sessions · OI +12,030 · +898.1 pts (+3.59%) · 🟢 long build-up'.
    Each run starts from the close before it (oi_before / px_before before s0 = 0). A run holding
    a session in `roll` (the previous contract's last ones) says so: part of its OI moved over.
    Fewer than 3 sessions: one run each, the rest '—'."""
    n = i1 - s0 + 1
    if n <= 0:
        return [("", "—")] * 3
    ref = ref if ref is not None else oi
    out = []
    for p in np.array_split(np.arange(n), min(3, n)):
        if not len(p):
            continue
        a, z = int(p[0]) + s0, int(p[-1]) + s0
        o0 = oi[a - 1] if a > 0 else oi_before
        p0 = px[a - 1] if a > 0 else px_before
        d_oi = oi[z] - o0 if o0 is not None and pd.notna(o0) and pd.notna(oi[z]) else np.nan
        d_px = px[z] - p0 if p0 is not None and pd.notna(p0) and pd.notna(px[z]) else np.nan
        rng = f"{dates[a]:%a %d %b}" + (f" – {dates[z]:%a %d %b}" if z > a else "")
        k = z - a + 1
        txt = (f"{k} session{'s' if k != 1 else ''} · OI {_sg(d_oi)} · "
               + move_text(px[z], p0, pts))
        w = life_word(d_oi, ref[z], d_px, p0)
        if w:
            dot = ("🟢 " if w in ("long build-up", "short covering") else
                   "🔴 " if w in ("short build-up", "long unwinding") else "⚪ ")
            txt += " · " + dot + w
        if roll and roll & set(range(a, z + 1)):
            txt += f" · roll{(' (' + roll_lab + ')') if roll_lab else ''}"
        out.append((rng, txt))
    return out + [("", "—")] * (3 - len(out))


def contract_runs(life: dict, d, pts: bool = True) -> dict:
    """The hover's listing line and three runs for one contract as of session d (its candle):
    {lst, runs: [(range, line)] x 3, opens: date or None (window not open yet)}."""
    d = ob._day(d)
    dates = life["dates"]
    if d not in dates:
        return dict(lst="—", runs=[("", "—")] * 3, opens=None)
    i1 = dates.index(d)
    ws = window_start(life)
    n = i1 + 1
    lst = (f"{dates[0]:%a %d %b %Y}" + ("" if life["listed"] else " (archive / split starts here)")
           + f" · {n} session{'s' if n != 1 else ''}")
    s0 = next((i for i, x in enumerate(dates) if x >= ws), len(dates))
    if 0 < s0 <= i1:
        lst += f" · {life['oi'][s0 - 1]:,.0f} open before {dates[s0]:%a %d %b}"
    if life.get("base_px") and pd.notna(life["px"][i1]) and life["listed"]:
        lst += f" · underlying {move_text(life['px'][i1], life['base_px'], pts)} since"
    if ws > d:
        return dict(lst=lst, runs=[("", "—")] * 3, opens=ws)
    roll, lab = frozenset(), ""
    pe = life.get("prev_e")
    if pe is not None and any(x >= pe for x in dates):
        upto = [i for i, x in enumerate(dates) if x <= pe]
        roll, lab = frozenset(upto[-ROLL_N:]), f"{pe:%d %b} expiry"
    runs = life_runs(dates, life["oi"], life["px"], s0, i1, 0.0 if life["listed"] else np.nan,
                     life.get("base_px"), roll, lab, pts)
    return dict(lst=lst, runs=runs, opens=None)


def cycle_as_of(hist: pd.DataFrame, d, usual_by_start: Optional[dict] = None) -> dict:
    """cycle_read() as it stood after session `d`: since the session after the expiry before it.
    usual_by_start: {cycle start: {sessions into the cycle: usual % growth}} built only from cycles
    finished BEFORE that start (point in time: a past session is never judged against its own
    cycle's outcome). Index only; {} when none."""
    d = ob._day(d)
    h = hist[hist["trade_date"] <= d]
    exp = h.loc[h["is_expiry"].astype(bool) & (h["trade_date"] < d), "trade_date"]
    if exp.empty:
        return {}
    start = h.loc[h["trade_date"] > exp.max(), "trade_date"].min()
    if pd.isna(start):
        return {}
    # judge against the usual growth after as many sessions as the read counts (an index's expiry
    # session is left out of it, so counting it would compare with one session too many)
    k = cycle_read(h, start).get("sessions")
    usual = ((usual_by_start or {}).get(start) or {}).get(k, np.nan)
    return cycle_read(h, start, usual) if k else {}


def oi_rank(hist: pd.DataFrame) -> float:
    """Share of the previous 60 sessions whose |total OI change %| was smaller than today's."""
    if bool(hist["is_expiry"].iloc[-1]):
        return np.nan            # expiry day holds the old position and its roll side by side
    x = hist.loc[~hist["is_expiry"], "d_oi_pct"].abs()
    past = x.iloc[:-1].dropna().tail(RANK_N)
    if len(past) < RANK_MIN or pd.isna(x.iloc[-1]):
        return np.nan
    return float((past < x.iloc[-1]).mean())


def usual_growth(all_months: pd.DataFrame, day, k: int, n: int = CYCLES) -> float:
    """Median % growth of total OI over the first `k` sessions of the last `n` finished cycles.
    Index OI climbs through every cycle and falls at expiry, so 'up 6%' alone is no build-up."""
    tot = all_months.groupby("trade_date")["oi"].sum()
    chg = all_months.groupby("trade_date")["d_oi"].sum(min_count=1)
    days = [d for d in sorted(tot.index) if d < ob._day(day)]
    exp = [e for e in sorted(all_months["expiry"].unique()) if e in tot.index and e < ob._day(day)]
    out = []
    for a, b in zip(exp[:-1], exp[1:]):
        cyc = [d for d in days if a < d < b][:k]
        if len(cyc) < k or chg.reindex(cyc).isna().any():
            continue
        base = tot[cyc[0]] - chg[cyc[0]]
        if base > 0:
            out.append(100 * chg.reindex(cyc).sum() / base)
    return float(np.median(out[-n:])) if len(out) >= 4 else np.nan


def usual_table(all_months: pd.DataFrame, starts, kmax: int = 30, n: int = CYCLES) -> dict:
    """{cycle start: {k: usual_growth(all_months, start, k)}} — the same numbers, built in one pass:
    every finished cycle's cumulative growth path is computed once (usual_growth regrouped the whole
    history per call: 1.3 s of a 2.2 s board)."""
    tot = all_months.groupby("trade_date")["oi"].sum()
    chg = all_months.groupby("trade_date")["d_oi"].sum(min_count=1)
    days = sorted(tot.index)
    exp = [e for e in sorted(all_months["expiry"].unique()) if e in tot.index]
    paths = []                                    # (cycle's end expiry, [growth % after 1, 2, .. sessions])
    for a, b in zip(exp[:-1], exp[1:]):
        cyc = [d for d in days if a < d < b]
        if not cyc:
            continue
        c = chg.reindex(cyc)
        base = tot[cyc[0]] - c.iloc[0]
        if not base > 0:
            continue
        cum = 100 * c.cumsum() / base
        ok = c.notna().cumprod().astype(bool)       # a gap ends the usable part of the path
        paths.append((b, [float(v) for v, g in zip(cum, ok) if g]))
    out = {}
    for s0 in starts:
        s0 = ob._day(s0)
        done = [p for e, p in paths if e < s0]
        row = {}
        for k in range(1, kmax + 1):
            v = [p[k - 1] for p in done if len(p) >= k][-n:]
            row[k] = float(np.median(v)) if len(v) >= 4 else np.nan
        out[s0] = row
    return out


def cycle_read(hist: pd.DataFrame, start, usual: float = np.nan) -> dict:
    """Price and OI since the close of the previous expiry: the cycle so far in one word.

    OI is the sum of the daily changes, so contracts that expired inside the window do not
    fake an unwinding; price is the underlying's, so no contract switch is in it. An index's
    expiry session is left out (see SETTLE). The word judges OI against the `usual` growth of
    earlier cycles at the same point when that is known."""
    h = hist[hist["trade_date"] >= ob._day(start)] if start is not None else hist.iloc[:0]
    if "is_expiry" in h and len(h) and bool(h["is_expiry"].iloc[-1]) and h["state"].iloc[-1] == SETTLE:
        h = h.iloc[:-1]
    if h.empty or h["d_oi"].isna().any():
        return {}
    base = h["oi"].iloc[0] - h["d_oi"].iloc[0]
    p0, p1 = h["prev"].iloc[0], h["spot"].iloc[-1]
    if not (base > 0) or not (p0 > 0) or not np.isfinite(p1):
        return {}
    d = float(h["d_oi"].sum())
    return dict(sessions=len(h), start=h["trade_date"].iloc[0], oi_pct=100 * d / base,
                px_pct=100 * (p1 / p0 - 1), usual=usual,
                state=state_of(p1 - p0, *((d, p1, base + d) if not np.isfinite(usual) else
                                          (d - usual / 100 * base, p1, base + d))))


def roll_curve(all_months: pd.DataFrame, day, n: int = ROLL_EXPIRIES) -> pd.DataFrame:
    """Share of OI already out of the expiring month, by sessions left, over the last `n`
    finished expiries: 20 / 50 / 80%."""
    cal = sorted(all_months["trade_date"].unique())
    pos = {d: i for i, d in enumerate(cal)}
    done = [e for e in sorted(all_months["expiry"].unique()) if e in pos and e < ob._day(day)][-n:]
    tot = all_months.groupby("trade_date")["oi"].sum()
    rows = []
    for e in done:
        mine = all_months[all_months["expiry"] == e].set_index("trade_date")["oi"]
        for k in range(0, 16):
            i = pos[e] - k
            if i < 0:
                break
            d = cal[i]
            # only while this contract is the front one
            front = all_months.loc[all_months["trade_date"] == d, "expiry"].min()
            if front == e and tot.get(d, 0) > 0 and d in mine.index:
                rows.append((k, 1 - mine[d] / tot[d]))
    r = pd.DataFrame(rows, columns=["left", "rolled"])
    if r.empty:
        return pd.DataFrame(columns=["left", "lo", "mid", "hi", "n"])
    q = r.groupby("left")["rolled"]
    return pd.DataFrame({"lo": q.quantile(.2), "mid": q.median(), "hi": q.quantile(.8),
                         "n": q.size()}).reset_index()


# ── data access ─────────────────────────────────────────────────────────────────────────
def get_futures_universe(trade_date) -> dict:
    d = query_dataframe(
        """SELECT instrument, symbol FROM fno_bhavcopy WHERE trade_date = ?
           AND instrument IN ('FUTIDX', 'FUTSTK') GROUP BY 1, 2 HAVING SUM(open_interest) > 0""",
        [ob._as_date(trade_date)])
    rank = {s: i for i, s in enumerate(ob.INDEX_ORDER)}
    idx = d.loc[d["instrument"] == "FUTIDX", "symbol"].tolist()
    return {"index": sorted(idx, key=lambda s: (rank.get(s, 99), s)),
            "stock": sorted(d.loc[d["instrument"] == "FUTSTK", "symbol"])}


def get_futures_board(trade_date, symbol: str) -> dict:
    """Everything the page draws for one underlying as of one session. {} when there is none."""
    day = ob._as_date(trade_date)
    inst = _inst(symbol, day)
    start = (ob._day(day) - pd.Timedelta(days=LOOKBACK_DAYS)).date()
    far = (ob._day(day) - pd.Timedelta(days=330)).date()      # 8 expiries for the roll curve
    adj = ob._adjustment_after(symbol, start, day) if inst == "FUTSTK" else None
    raw = query_dataframe(
        """SELECT trade_date, expiry_date, open_price, high_price, low_price, close_price, contracts, value_lacs,
                  open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = ? AND trade_date >= ? AND trade_date <= ?""",
        [symbol, inst, far, day])
    if raw.empty:
        return {}
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    today = raw[raw["trade_date"] == ob._day(day)]
    if today.empty or not today["open_interest"].sum() > 0:
        return {}
    # lot of the nearest month with positions, read over its recent sessions: on a day it did
    # not trade, the divisor of one OI figure is not the lot (Nifty FPI: 8,800 for 2,200)
    front = today.loc[today["open_interest"] > 0, "expiry_date"].min()
    mine = raw[raw["expiry_date"] == front].assign(strike_price=0.0)
    if adj:                                    # the lot before a split is another lot
        mine = mine[mine["trade_date"] >= ob._day(adj)]
    mine = mine[mine["contracts"] > 0].sort_values("trade_date")
    lot = ob.infer_lot(mine.tail(5)) if len(mine) else ob.infer_lot(today.assign(strike_price=0.0))
    cal = query_dataframe("""SELECT DISTINCT trade_date FROM index_data
                             WHERE index_name = 'Nifty 50' AND trade_date BETWEEN ? AND ?""", [far, day])
    sessions = list(pd.to_datetime(cal["trade_date"])) if not cal.empty else []
    every = prepare_months(raw, lot, sessions)
    cut = ob._day(max(start, adj) if adj else start)
    months = every[every["trade_date"] >= cut].copy()
    # Each month's OWN lot. All-months figures stay in shares ÷ the near month's lot (shares carry over in
    # a roll, so one divisor keeps the total roll-neutral); one month's own figures need its own lot —
    # the Jan-2027 series trades in revised lots (HDFCBANK 550 -> 750, BHEL 2,625 -> 1,250, ...)
    lots = {}
    for e, f in raw[raw["trade_date"] >= cut].groupby("expiry_date"):
        f = f[f["contracts"] > 0].sort_values("trade_date").tail(5)
        lots[ob._day(e)] = ob.infer_lot(f.assign(strike_price=0.0)) if len(f) else None
    k = months["expiry"].map(lambda e: (lot / lots[e]) if lot and lots.get(e) else 1.0).astype("float64")
    months["lot_m"] = months["expiry"].map(lambda e: lots.get(e) or lot)
    months["oi_c"], months["d_oi_c"] = months["oi"] * k, months["d_oi"] * k
    # in old units on the ex-date itself: its change compares two different shares
    if adj:
        months.loc[months["trade_date"] == months["trade_date"].min(), ["d_oi", "d_px"]] = np.nan
    spot = ob.blank_prev(ob._spot_frame(symbol, start, day), adj)
    hist = session_states(months, spot, inst)
    past = [e for e in sorted(every["expiry"].unique()) if e < ob._day(day)
            and (every["trade_date"] == e).any()]
    prev_exp = past[-1] if past else None
    days = sorted(hist["trade_date"])
    cyc = next((d for d in days if prev_exp is None or d > prev_exp), None)
    now = hist.iloc[-1]
    mt = months_today(months, day, float(now["spot"]) if np.isfinite(now["spot"]) else None)
    return dict(symbol=symbol, inst=inst, day=day, lot=lot, months=months, hist=hist, today=mt,
                prev_expiry=prev_exp, cycle_start=cyc, cycle=cycle_read(
                    hist, cyc, usual_growth(every, day, cycle_read(hist, cyc).get("sessions", 0))
                    if inst == "FUTIDX" and cycle_read(hist, cyc) else np.nan),
                # usual all-months OI growth by the k-th session of a cycle (index only), per cycle start,
                # from the cycles finished before it — for the hover's cycle read of any session shown
                usual_by_start=usual_table(every, hist.loc[hist["is_expiry"].astype(bool).shift(fill_value=False),
                                                           "trade_date"]) if inst == "FUTIDX" else {},
                lots=lots,
                # the hover's contract life (listing, thirds): every month over the long window, the
                # underlying's close over it (a split's earlier sessions are cut by contract_life)
                every=every[every["trade_date"] >= ob._day(adj)] if adj else every,
                spot_all=_close_series(symbol, far, day, adj),
                rank=oi_rank(hist), curve=pd.DataFrame(columns=["left", "lo", "mid", "hi", "n"])
                if adj else roll_curve(every, day), adjusted=adj,
                missing=[d for d in sessions if days and days[0] <= d <= ob._day(day) and d not in set(days)])


def _close_series(symbol: str, start, day, adj=None) -> pd.Series:
    """The underlying's official close per session (index or stock), from a split on only."""
    try:
        sp = ob._spot_frame(symbol, start, day)["close"]
    except Exception:                                                  # noqa: BLE001 - hover extra
        return pd.Series(dtype=float)
    return sp[sp.index >= ob._day(adj)] if adj else sp


def get_stock_futures_scan(trade_date) -> pd.DataFrame:
    """One row per F&O stock: who did what today and this week, all months together."""
    day = ob._as_date(trade_date)
    ses = query_dataframe("""SELECT DISTINCT trade_date d FROM fno_bhavcopy WHERE trade_date <= ?
                             AND instrument = 'FUTSTK' ORDER BY 1 DESC LIMIT 12""", [day])
    ses = [ob._as_date(x) for x in ses["d"]]
    if not ses or ses[0] != day:
        return pd.DataFrame()
    r = query_dataframe(
        """SELECT symbol, trade_date, expiry_date, close_price, contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE instrument = 'FUTSTK' AND trade_date >= ? AND trade_date <= ?""",
        [ses[-1], day])
    r["trade_date"] = pd.to_datetime(r["trade_date"])
    spot = query_dataframe(
        """SELECT symbol, close_price c, prev_close p FROM daily_data WHERE trade_date = ?
           ORDER BY symbol, CASE series WHEN 'EQ' THEN 0 ELSE 1 END""", [day])
    spot = spot.drop_duplicates("symbol").set_index("symbol")
    ca = ob.adjustments(ses[-1], day)
    prev_day = ses[1] if len(ses) > 1 else day
    sec = query_dataframe("SELECT symbol, sector FROM v_sector_master", [])
    sec = dict(zip(sec["symbol"], sec["sector"]))
    out = []
    for sym, g in r.groupby("symbol"):
        if not (g["trade_date"] == ob._day(day)).any():
            continue
        m = prepare_months(g, None, ses)
        per = m.groupby("trade_date").agg(oi=("oi", "sum"), d_oi=("d_oi", lambda v: v.sum(min_count=1)))
        s = spot.loc[sym] if sym in spot.index else None
        sp = pd.DataFrame({c: [float(s[k]) if s is not None else np.nan] for c, k in
                           (("open", "c"), ("high", "c"), ("low", "c"), ("close", "c"), ("prev", "p"))},
                          index=[ob._day(day)])
        n = totals(m[m["trade_date"] == ob._day(day)], sp if s is not None else sp.iloc[:0]).iloc[-1]
        if not n["oi"] > 0 or not np.isfinite(n["px"]):
            continue
        adj = ca.get(sym)
        fresh = adj is not None and adj > prev_day             # ex-date today: nothing compares
        px = float(n["spot"]) if np.isfinite(n["spot"]) else float(n["px"])
        past = per["d_oi"].abs().iloc[:-1].dropna().tail(10)
        usual = float(past.median()) if len(past) >= 5 and not adj else np.nan
        k = per.tail(5)
        if len(k) < 5 or k["d_oi"].isna().any():
            k = k.iloc[:0]
        base5 = k["oi"].iloc[0] - k["d_oi"].iloc[0] if len(k) else np.nan
        st = "Unclear" if fresh else n["state"]
        note = f"split / bonus / demerger {adj:%d %b}" if adj else "" if n["spot_ok"] else "⚠ future and spot disagree"
        out.append({
            "Symbol": sym, "Sector": sec.get(sym, "—"), "Close": px,
            "Day %": 100 * (px / s["p"] - 1) if s is not None and s["p"] > 0 and not fresh else np.nan,
            "state": st, "lean": lean_of(st),
            "OI ₹ Cr": n["oi"] * px / 1e7,
            "OI change %": np.nan if fresh else n["d_oi_pct"],
            "OI 5 sessions %": 100 * k["d_oi"].sum() / base5 if len(k) == 5 and base5 > 0 and not adj else np.nan,
            "Activity ×": abs(n["d_oi"]) / usual if usual and usual > 0 else np.nan,
            "Carry % a year": n["carry"], "Basis %": 100 * n["basis"] / px if np.isfinite(n["basis"]) else np.nan,
            "Rolled %": 100 * n["rolled"], "Turnover ₹ Cr": float(
                g.loc[g["trade_date"] == ob._day(day), "value_lacs"].sum()) / 100, "Note": note})
    d = pd.DataFrame(out)
    if d.empty:
        return d
    front = min(ob._as_date(x) for x in r.loc[r["trade_date"] == ob._day(day), "expiry_date"])
    d = d.sort_values("OI ₹ Cr", ascending=False).reset_index(drop=True)
    d.attrs.update(expiry=front, left=ob.sessions_left(day, front))
    return d
