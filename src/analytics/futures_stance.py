"""
Futures stance board: the Commodity Market stance table, rebuilt for NSE index and stock futures,
one row per month (all months together, near, next, far).

Ported from Commodity_Forex_Market/cfm/analytics/stance.py. The RULE is the same (21-session
move, z-scored against its own trailing year, quarter-sigma dead band). The evidence is NOT
borrowed: every number this module quotes was re-measured on the NSE file by
scripts/study_futures_stance.py, and the constants below are that study's output.

Traps a month-by-month table walks into, each handled here:

1. THE ROLL. "Near" today is the December contract; 21 sessions ago "near" was November. A
   price series that switches contract books the basis as a move. Every return here is
   close-over-close of ONE contract on two adjacent sessions, chained; a slot's series moves to
   the next contract without ever comparing two contracts' prices.
2. A MONTH'S OWN OPEN INTEREST IS THE CALENDAR. A contract's positions rise from nothing as the
   one before it nears expiry and fall to nothing into its own. Its 21-session change is mostly
   which point of its life it is at. Every open-interest reading of a month is therefore judged
   against what the same symbol's previous contracts held at the SAME sessions-to-expiry
   (`usual`), and the word comes from the excess, not the raw change.
3. THE FAR MONTH IS NEVER 21 SESSIONS OLD while it is far: it lists about 63 sessions before
   expiry and stops being far at about 42. Its window is its own life so far, and under
   MIN_AGE sessions it gets no word.
4. LOT REVISIONS. NSE revises lots for later months (HDFCBANK 550 -> 750). Open interest is kept
   in SHARES for every comparison, which no lot revision touches; contracts are for display.
5. SPLITS / BONUSES / DEMERGERS. On the ex-date the exchange re-issues the contract: the
   previous close is in old units and the share count of open interest jumps. That session's
   return and open-interest change are blanked, and earlier open interest is rescaled by the
   jump measured on the contracts open both days.
6. A STOCK NEW TO F&O, OR BACK AFTER A SPELL OUT. The stance needs ~141 sessions of returns; on
   the sessions a stock had no futures its own adjusted cash return stands in (`_with_cash`), so
   RADICO or MAHABANK read from their first F&O day. Futures returns are never replaced. Open
   interest is NOT bridged: a 21-row OI window across a gap is not a 21-session change. A window
   that still spans more than STALE_DAYS calendar days (cash missing too) reads "no data".
7. EXPIRY DAY. The settling month and its replacement are both counted in the total: index
   total open interest "rises" on 92% of expiry days. The session's own change gets no word.
"""
from __future__ import annotations

import warnings
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob
from src.data.repository import query_dataframe

MOM_N = 21              # the move the stance is read on, in sessions
MOM_MIN = 15            # fewest returns a window may hold and still be called a 21-session move
Z_WIN, Z_MIN = 252, 126
DEAD = 0.25             # |z| under this = FLAT
STALE_DAYS = 45         # 21 rows spanning more calendar days than this crossed a gap
WARMUP = MOM_MIN + Z_MIN

USUAL_N, USUAL_MIN = 8, 4   # previous contracts behind "usual at this point of the life"
MIN_AGE = 3             # a month younger than this has no open-interest word
OI_DEAD = 0.05          # |excess| under 5% in log terms = open interest as usual
RANK_N, RANK_MIN = 120, 40
PRESS_H = 10
PRESS_MIN_FIT = 2000
MAX_RET = 0.30          # a futures close 30% from the previous one is a change of units ...
CONFIRM = 0.05          # ... unless the stock's own cash move that day agrees within this (`_confirmed`)
SLOTS = ("all", "near", "next", "far")
SETTLED = "settled"          # the contract that ended at an expiry day's close: a row of that day only

STANCE_CHIP = {"long": "▲ LONG", "short": "▼ SHORT", "flat": "■ FLAT", "no data": "—"}


# ── raw file ──────────────────────────────────────────────────────────────────────────────
def _raw(end) -> pd.DataFrame:
    r = query_dataframe(
        """SELECT symbol, instrument, trade_date, expiry_date, close_price, contracts, value_lacs,
                  open_interest
           FROM fno_bhavcopy WHERE instrument IN ('FUTIDX', 'FUTSTK') AND trade_date <= ?
             AND expiry_date >= trade_date""", [ob._as_date(end)])
    if r.empty:
        return r
    r["trade_date"] = pd.to_datetime(r["trade_date"]).astype("datetime64[ns]")
    r["expiry_date"] = pd.to_datetime(r["expiry_date"]).astype("datetime64[ns]")
    for c in ("close_price", "contracts", "value_lacs", "open_interest"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    # an index and a stock never share a symbol; a duplicated row (re-ingested file) keeps the last
    r = r.drop_duplicates(["symbol", "trade_date", "expiry_date"], keep="last")
    # MONTHLY CONTRACTS ONLY. Midcap Select listed WEEKLY futures until May 2023 (up to 10 expiries
    # a day, most never traded): its near / next / far were weeklies and its 'usual' a weekly cycle.
    # Monthly = the last listed expiry of its calendar month for that symbol.
    # Picked PER SESSION: NSE re-dates live contracts (BANKNIFTY 1 Jan 2025: 29 Jan -> 30 Jan when its
    # expiry day moved Wed -> Thu). A whole-file 'last expiry of the month' kept only the 30 Jan
    # contract and deleted every session that still listed 29 Jan (28 symbol-days, all in roll weeks).
    ym = r["expiry_date"].dt.to_period("M")
    last = r.groupby([r["symbol"], r["trade_date"], ym])["expiry_date"].transform("max")
    r = r[r["expiry_date"] == last].copy()
    # ... and one contract keeps ONE expiry: the date it actually settled on (the expiry on its last
    # row), so the re-dated or holiday-shifted month stays one chained series. Rows listed before a
    # re-dating carry the final date: at most a session's difference in 'sessions left'.
    r = r.sort_values("trade_date")
    ym = r["expiry_date"].dt.to_period("M")
    r["expiry_date"] = r.groupby([r["symbol"], ym])["expiry_date"].transform("last")
    # A renamed company is one series: ZOMATO -> ETERNAL, TATAMOTORS -> TMPV, LTI -> LTIM -> LTM,
    # ICICIPRULI -> ICICILIFE ... Split, the new name restarts the 141-session warm-up and reads
    # 'no data' for half a year; and NSE files corporate actions under the CURRENT name.
    ren = _renames(r)
    if ren:
        r["symbol"] = r["symbol"].map(lambda x: ren.get(x, x))
        r = r.drop_duplicates(["symbol", "trade_date", "expiry_date"], keep="last")
    r = r.reset_index(drop=True)
    r.attrs["renames"] = ren
    return r


RENAME_OI, RENAME_PX = np.log(1.12), 0.04


def _renames(r: pd.DataFrame) -> dict:
    """{old symbol: final symbol} for futures series that continue under a new name.

    Two sources, both required to be CONTIGUOUS in the file (old's last session is the one before
    new's first): NSE's symbol-change list (config/symbol_changes.csv), and the signature every
    rename since 2022 shows and nothing else does -- the same open interest (within 12%) and the
    same price (within 4%) carried to the next session. ICICIPRULI -> ICICILIFE (23 Oct 2026) is
    not in the list yet; the nearest false pair, SYNGENE -> VMM, is a 72% price gap. A symbol that
    left F&O and a different company that joined the next day never shares both."""
    f = r[r["instrument"] == "FUTSTK"]
    if f.empty:
        return {}
    cal = np.array(sorted(r["trade_date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    by = f.groupby(["symbol", "trade_date"]).agg(oi=("open_interest", "sum"),
                                                 px=("close_price", "median")).reset_index()
    span = by.groupby("symbol")["trade_date"].agg(["min", "max"])
    ends = {}
    for sym, (a, b) in span.iterrows():
        if pos[b] < len(cal) - 1:
            ends.setdefault(pos[b], []).append(sym)
    starts = {}
    for sym, (a, b) in span.iterrows():
        if pos[a] > 0:
            starts.setdefault(pos[a] - 1, []).append(sym)
    look = by.set_index(["symbol", "trade_date"])
    listed = set()
    try:
        from src.core.config import PROJECT_ROOT
        from pathlib import Path
        sc = pd.read_csv(Path(PROJECT_ROOT) / "config" / "symbol_changes.csv")
        listed = set(zip(sc["old_symbol"].astype(str), sc["new_symbol"].astype(str)))
    except Exception:                                                  # noqa: BLE001
        pass
    out = {}
    for i, olds in ends.items():
        for o in olds:
            for n in starts.get(i, []):
                a, b = look.loc[(o, cal[i])], look.loc[(n, cal[i + 1])]
                same = (a["oi"] > 0 and b["oi"] > 0 and a["px"] > 0 and b["px"] > 0
                        and abs(np.log(b["oi"] / a["oi"])) < RENAME_OI
                        and abs(np.log(b["px"] / a["px"])) < RENAME_PX)
                if (o, n) in listed or same:
                    out[o] = n
    # chains: LTI -> LTIM -> LTM
    for o in list(out):
        seen, n = {o}, out[o]
        while n in out and n not in seen:
            seen.add(n)
            n = out[n]
        out[o] = n
    return out


def _unit_days(start, end) -> set:
    """(symbol, day) of every change of units: corp_actions, plus an EQ open 25% off the previous
    close (TATAMOTORS' demerger is not in corp_actions)."""
    out = set()
    _FACTORS.clear()
    try:
        f = query_dataframe("""SELECT symbol, ex_date d, share_factor f FROM corp_actions
                               WHERE ex_date > ? AND ex_date <= ? AND share_factor > 0
                                 AND ABS(share_factor - 1) > 0.001""", [start, end])
        _FACTORS.update({(sy, pd.Timestamp(x).normalize()): float(v)
                         for sy, x, v in zip(f["symbol"], f["d"], f["f"]) if pd.notna(x)})
    except Exception:                                                  # noqa: BLE001
        pass
    marks = ", ".join("?" * len(ob.ADJ_KINDS))
    for sql, par in (
            (f"""SELECT symbol, ex_date d FROM corp_actions WHERE ex_date > ? AND ex_date <= ?
                 AND (kind IN ({marks}) OR ABS(COALESCE(share_factor, 1) - 1) > 0.001)""",
             [start, end, *ob.ADJ_KINDS]),
            (f"""SELECT symbol, trade_date d FROM daily_data
                 WHERE trade_date > ? AND trade_date <= ? AND series = 'EQ' AND prev_close > 0
                   AND open_price > 0 AND ABS(open_price / prev_close - 1) > {ob.ADJ_JUMP}""",
             [start, end])):
        try:
            d = query_dataframe(sql, par)
        except Exception:                                              # noqa: BLE001
            continue
        out |= {(s, pd.Timestamp(x).normalize()) for s, x in zip(d["symbol"], d["d"]) if pd.notna(x)}
    return out


_FACTORS: dict = {}     # (symbol, ex-date) -> the exchange's share factor (2.0 for a 1:1 bonus)


# ── cash bridge: a stock's own price on the sessions it had no futures ──────────────────────
CASH_BACK = Z_WIN + MOM_N - 1   # returns one stance reading rests on: a year of 21-session moves


def _cash(start, end, ren: dict) -> pd.DataFrame:
    """symbol, trade_date, r: the stock's corporate-action adjusted EQ close-over-close return.

    A stock new to F&O (RADICO, MAHABANK ... joined 2026) has years of cash history and no
    futures history: without it the 21-session move against its own year reads 'no data' for the
    first ~141 sessions. The futures close and the cash close move together (correlation 0.985
    over 243,000 stock-days); carry differs by a few basis points a day, nothing a 21-session
    move notices. Indices have no row here (index futures run from the start of the file)."""
    empty = pd.DataFrame({"symbol": pd.Series(dtype=object), "trade_date": pd.Series(dtype="datetime64[ns]"),
                          "r": pd.Series(dtype="float64")})
    try:
        from src.analytics.adjusted_returns import open_gap_sql, ret_sql
        x = query_dataframe(f"""SELECT b.symbol, b.trade_date, {ret_sql('b')} / 100.0 r, {open_gap_sql('b')} gap
                                FROM daily_data b
                                WHERE b.series = 'EQ' AND b.trade_date >= ? AND b.trade_date <= ?""",
                            [start, end])
    except Exception:                                                  # noqa: BLE001 - no bridge
        return empty
    if x.empty:
        return empty
    # the cash file keeps the name of the day: an old ticker is the same company under its current
    # futures name (the futures renames, plus NSE's list for a rename that predates F&O entry)
    names = dict(ren)
    try:
        from src.core.config import PROJECT_ROOT
        from pathlib import Path
        sc = pd.read_csv(Path(PROJECT_ROOT) / "config" / "symbol_changes.csv")
        for o, n in zip(sc["old_symbol"].astype(str), sc["new_symbol"].astype(str)):
            names.setdefault(o, n)
    except Exception:                                                  # noqa: BLE001
        pass
    for o in list(names):
        seen, n = {o}, names[o]
        while n in names and names[n] not in seen:
            seen.add(n)
            n = names[n]
        names[o] = n
    x["symbol"] = x["symbol"].map(lambda s: names.get(s, s))
    x["trade_date"] = pd.to_datetime(x["trade_date"]).astype("datetime64[ns]")
    x["r"] = pd.to_numeric(x["r"], errors="coerce").astype("float64")
    x = x.drop_duplicates(["symbol", "trade_date"], keep="last")
    # the futures rule's guard: a 30% close-to-close is a change of units, unless the stock opened near its
    # previous close and traded there (POLICYBZR 24 Sep 2026: open -10%, close -36%)
    gap = pd.to_numeric(x["gap"], errors="coerce").abs()
    x["r"] = x["r"].where((x["r"].abs() < MAX_RET) | (gap <= ob.ADJ_JUMP))
    return x.drop(columns="gap").reset_index(drop=True)


def _with_cash(a: pd.DataFrame, cash: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The return series the stance is read on: one row per panel row (`pid` = its index), plus
    cash rows (`pid` = -1) on the sessions the symbol had NO futures, up to CASH_BACK sessions
    before a futures session, in every slot the symbol fills.

    Futures returns are never replaced. The only futures rows that take the cash return are a
    stint's FIRST session (every contract is new that day: no futures close to compare with).
    `cash_n` = cash returns among the CASH_BACK the reading rests on; `f_since` = the first
    session of the current futures stint."""
    base = a[["symbol", "slot", "trade_date", "ret1"]].copy()
    base["pid"] = a.index.to_numpy()
    base["is_cash"] = 0.0
    fut = a.loc[a["slot"] == "all", ["symbol", "trade_date"]].drop_duplicates()
    if cash is None or cash.empty:
        base["f_since"] = pd.NaT
        return base
    syms = set(fut["symbol"].astype(str))
    c = cash[cash["symbol"].isin(syms)]
    cal = np.array(sorted(set(fut["trade_date"]).union(set(c["trade_date"]))), dtype="datetime64[ns]")
    pos = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    f = fut.assign(p=fut["trade_date"].map(pos).to_numpy(), fp=lambda d: d["p"].astype(float), isf=1)
    k = c.merge(fut.assign(_f=1), on=["symbol", "trade_date"], how="left")
    entry_r = k[k["_f"].notna()][["symbol", "trade_date", "r"]]
    k = k[k["_f"].isna()]
    k = k.assign(p=k["trade_date"].map(pos).to_numpy(), fp=np.nan, isf=0)
    u = pd.concat([f[["symbol", "p", "fp", "isf", "trade_date"]], k[["symbol", "p", "fp", "isf", "trade_date", "r"]]],
                  ignore_index=True).sort_values(["symbol", "p"])
    u["nxt"] = u.groupby("symbol", sort=False)["fp"].bfill()
    seed = u[(u["isf"] == 0) & (u["nxt"] - u["p"] <= CASH_BACK)]
    # a stint begins where the symbol's previous calendar session had no futures row
    ff = f.sort_values(["symbol", "p"])
    start = ff["p"].ne(ff.groupby("symbol", sort=False)["p"].shift() + 1)
    stint = ff.assign(f_since=ff["trade_date"].where(start))
    stint["f_since"] = stint.groupby("symbol", sort=False)["f_since"].ffill()
    base = base.merge(stint[["symbol", "trade_date", "f_since"]], on=["symbol", "trade_date"], how="left")
    first = stint.loc[start, ["symbol", "trade_date"]].merge(entry_r, on=["symbol", "trade_date"])
    if len(first):
        base = base.merge(first.rename(columns={"r": "_er"}), on=["symbol", "trade_date"], how="left")
        take = base["ret1"].isna() & base["_er"].notna()
        base.loc[take, "ret1"] = base.loc[take, "_er"]
        base.loc[take, "is_cash"] = 1.0
        base = base.drop(columns="_er")
    slots = a.loc[a["slot"] != SETTLED, ["symbol", "slot"]].drop_duplicates()
    sd = seed[["symbol", "trade_date", "r"]].merge(slots, on="symbol")
    sd = sd.rename(columns={"r": "ret1"}).assign(pid=-1, is_cash=1.0, f_since=pd.NaT)
    return pd.concat([base, sd[base.columns]], ignore_index=True)


def _far_bridge(a: pd.DataFrame) -> pd.DataFrame:
    """Far-month return rows for the expiry days, on which no far month is listed (the new one starts a session later). The
    month that was far until that close is the next one now: its return that day belongs to the far series, or the
    21-session move skips a session every cycle. Read by the stance only (`pid` = -1): the panel gets no such row."""
    x = a.loc[a["slot"].isin(["next", "far"]), ["symbol", "trade_date", "slot", "ret1"]]
    x = x.merge(a.loc[a["settle"], ["symbol", "trade_date"]], on=["symbol", "trade_date"])
    x = x[~x.duplicated(["symbol", "trade_date"], keep=False)]                # both listed: the far month has its own row
    return x[x["slot"] == "next"].assign(slot="far", pid=-1, is_cash=0.0, f_since=pd.NaT)


# ── panel ─────────────────────────────────────────────────────────────────────────────────
def _confirmed(r: pd.DataFrame, ret: pd.Series, cash: pd.DataFrame) -> np.ndarray:
    """Futures moves of MAX_RET or more that the stock itself made in cash that day (within CONFIRM)."""
    if cash is None or cash.empty:
        return np.zeros(len(r), dtype=bool)
    big = cash.loc[cash["r"].abs() >= MAX_RET - CONFIRM, ["symbol", "trade_date", "r"]]
    if big.empty:
        return np.zeros(len(r), dtype=bool)
    c = r[["symbol", "trade_date"]].merge(big, on=["symbol", "trade_date"], how="left")["r"].to_numpy(dtype="float64")
    return np.abs(ret.to_numpy(dtype="float64") - c) <= CONFIRM


def build_panel(end, with_cash: bool = False):
    """One row per symbol x session x slot ('all', 'near', 'next', 'far'), every reading causal; on an expiry day also a
    'settled' row, the contract that ended at that close.

    Columns: symbol, inst, slot, trade_date, expiry, left (sessions to expiry, 0 on the day), age
    (sessions since the contract's first row), ret1, px, turn (Rs Cr), vol (contracts traded),
    oi (shares, rescaled across changes of units), d_oi (shares, this session), unit (ex-date),
    and the derived mom / z / stance / oi words (see `_derive`)."""
    r = _raw(end)
    if r.empty:
        return (pd.DataFrame(), pd.DataFrame()) if with_cash else pd.DataFrame()
    cal = np.array(sorted(r["trade_date"].unique()), dtype="datetime64[ns]")
    pos = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    r["i"] = r["trade_date"].map(pos).astype(int)
    # sessions left: counted on the file's own sessions up to its last one, then the exchange calendar
    last = pd.Timestamp(cal[-1])
    exps = r["expiry_date"].unique()
    ex_i = {}
    for e in exps:
        e = pd.Timestamp(e)
        if e <= last:
            ex_i[e] = int(np.searchsorted(cal, np.datetime64(e), "right")) - 1
        else:
            ex_i[e] = len(cal) - 1 + ob.sessions_left(last, e)
    r["left"] = (r["expiry_date"].map(ex_i) - r["i"]).clip(lower=0).astype(int)

    ren = r.attrs.get("renames", {})
    units = {(ren.get(s_, s_), d) for s_, d in _unit_days(pd.Timestamp(cal[0]).date(), last.date())}
    known = {(ren.get(s_, s_), d): v for (s_, d), v in _FACTORS.items()}
    r["unit"] = [(s, d) in units for s, d in zip(r["symbol"], r["trade_date"])]

    r = r.sort_values(["symbol", "expiry_date", "trade_date"]).reset_index(drop=True)
    g = r.groupby(["symbol", "expiry_date"], sort=False)
    adj = g["i"].shift() == r["i"] - 1
    c0, p0, o0 = g["close_price"].shift(), g["contracts"].shift(), g["open_interest"].shift()
    ok = adj & (r["contracts"] > 0) & (p0 > 0) & (r["close_price"] > 0) & (c0 > 0) & ~r["unit"]
    ret = (r["close_price"] / c0 - 1).where(ok)
    c0_ = (pd.Timestamp(cal[0]) - pd.Timedelta(days=int(CASH_BACK * 1.6))).date()
    cash = _cash(c0_, last.date(), ren)
    r["ret1"] = ret.where((ret.abs() < MAX_RET) | _confirmed(r, ret, cash))
    first = g.cumcount() == 0
    r["age"] = g.cumcount()
    # a month's own change: against its previous session; a month listed today brings all its OI
    r["d_oi"] = np.where(adj, r["open_interest"] - o0, np.where(first, r["open_interest"], np.nan))
    r.loc[r["unit"], "d_oi"] = np.nan
    r["px"] = r["close_price"].where((r["contracts"] > 0) & (r["close_price"] > 0))
    r["turn"] = r["value_lacs"].fillna(0.0) / 100.0

    r = _rescale_units(r, known)

    # slot of each month on each session, nearest first, among the months still alive after that close. The file comes
    # out after the close, so on an expiry day the month that settled is gone: near = the next one. It keeps its own
    # slot, SETTLED: its last session's open interest is part of that day's total, and nothing else reads it.
    alive = r["expiry_date"] > r["trade_date"]
    r["k"] = r[alive].groupby(["symbol", "trade_date"])["expiry_date"].rank(method="dense").sub(1).reindex(r.index).fillna(-1).astype(int)
    cols = ["symbol", "instrument", "trade_date", "i", "expiry_date", "left", "age", "ret1", "px",
            "turn", "contracts", "open_interest", "d_oi", "unit", "oi_raw", "d_oi_raw"]
    m = r[r["k"] <= 2][cols + ["k"]].copy()
    m["slot"] = m["k"].map({-1: SETTLED, 0: "near", 1: "next", 2: "far"})
    m = m.drop(columns="k")

    # all months together: positions summed (a month that settled leaves both sides), price = the
    # nearest month that does not settle that session, cycle position = the front month's
    t = r.groupby(["symbol", "trade_date"], sort=False).agg(
        instrument=("instrument", "first"), i=("i", "first"), turn=("turn", "sum"),
        contracts=("contracts", "sum"), open_interest=("open_interest", "sum"),
        unit=("unit", "any"), front=("expiry_date", "min"), left=("left", "min"),
        oi_raw=("oi_raw", "sum")).reset_index()
    gs = r.groupby(["symbol", "trade_date"], sort=False)
    t["d_oi"] = gs["d_oi"].sum(min_count=1).to_numpy()
    t["d_oi_raw"] = gs["d_oi_raw"].sum(min_count=1).to_numpy()
    live = r[r["expiry_date"] > r["trade_date"]].sort_values("expiry_date")
    live = live.drop_duplicates(["symbol", "trade_date"])[["symbol", "trade_date", "expiry_date",
                                                           "ret1", "px"]]
    t = t.merge(live, on=["symbol", "trade_date"], how="left")
    # an expired month leaving the file is not a change of the book; the expiry-day sum is the
    # settlement, judged separately by `settle`
    t["age"] = 99
    t["slot"] = "all"
    # every month is placed on the ROLL CYCLE: the front month's sessions-left (`lf`) and its expiry
    # (`front`). A next month's open interest ramps 5M -> 27M shares in the four sessions before the
    # near one expires (BHEL), and cycles run 19-25 sessions, so its OWN sessions-to-expiry lines up
    # different stages of the roll; the front month's does not.
    cyc = t[["symbol", "trade_date", "front", "left"]].rename(columns={"left": "lf"})
    m = m.merge(cyc, on=["symbol", "trade_date"], how="left")
    t["lf"] = t["left"]
    a = pd.concat([t[cols + ["slot", "front", "lf"]], m], ignore_index=True)
    a = a.rename(columns={"instrument": "inst", "expiry_date": "expiry", "contracts": "vol",
                          "open_interest": "oi"})
    a["settle"] = (a["slot"] == "all") & (a["left"] == 0)
    a = a.sort_values(["symbol", "slot", "trade_date"]).reset_index(drop=True)
    a = _derive(a, cash)
    if not with_cash:
        return a
    return a, cash[cash["symbol"].isin(set(a.loc[a["inst"] == "FUTSTK", "symbol"]))].reset_index(drop=True)


def _rescale_units(r: pd.DataFrame, known: dict | None = None) -> pd.DataFrame:
    """Open interest before a change of units, in today's units. The jump is measured on the
    months open on both sides of the ex-date (positions barely move in a session; a 1:2 split
    doubles the share count)."""
    r["oi_raw"] = r["open_interest"]
    r["d_oi_raw"] = r["d_oi"]
    ex = r.loc[r["unit"], ["symbol", "trade_date"]].drop_duplicates()
    if ex.empty:
        return r
    for sym, day in zip(ex["symbol"], ex["trade_date"]):
        s = r[r["symbol"] == sym]
        on = s[s["trade_date"] == day].set_index("expiry_date")["open_interest"]
        before = s[s["trade_date"] < day]
        if before.empty:
            continue
        prev = before[before["trade_date"] == before["trade_date"].max()].set_index("expiry_date")["open_interest"]
        both = on.index.intersection(prev.index)
        if not len(both) or prev.loc[both].sum() <= 0:
            continue
        f = float(on.loc[both].sum() / prev.loc[both].sum())
        if not np.isfinite(f) or abs(np.log(f)) < np.log(1.15):
            continue                                   # rights / a small re-issue: units unchanged
        # the measured jump carries that session's real flow too (a few %): the exchange's own
        # factor when it agrees, the measurement when there is none (demergers) or it disagrees
        k_ = (known or {}).get((sym, pd.Timestamp(day)))
        if k_ and abs(np.log(f / k_)) < np.log(1.15):
            f = k_
        k = (r["symbol"] == sym) & (r["trade_date"] < day)
        r.loc[k, ["open_interest", "d_oi"]] = r.loc[k, ["open_interest", "d_oi"]] * f
    return r


def _usual(a: pd.DataFrame, col: str) -> pd.Series:
    """Median of `col` over the symbol's previous USUAL_N roll cycles, same slot, same front-month
    sessions-left. Causal: the previous cycle's row at the same point is about one cycle older."""
    key = a["slot"]
    d = pd.DataFrame({"symbol": a["symbol"], "key": key, "left": a["lf"], "cyc": a["front"],
                      "v": a[col]})
    d = d.sort_values(["symbol", "key", "left", "cyc"])
    # one value per contract at this point of its life (a month sits in one slot at a time)
    d = d.groupby(["symbol", "key", "left", "cyc"], sort=False)["v"].first().reset_index()
    gv = d.groupby(["symbol", "key", "left"], sort=False)["v"]
    lags = np.column_stack([gv.shift(k).to_numpy(dtype="float64") for k in range(1, USUAL_N + 1)])
    n = np.isfinite(lags).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows: no usual yet
        med = np.nanmedian(lags, axis=1)
    d["u"] = np.where(n >= USUAL_MIN, med, np.nan)
    look = d.set_index(["symbol", "key", "left", "cyc"])["u"]
    idx = pd.MultiIndex.from_arrays([a["symbol"], key, a["lf"], a["front"]])
    return pd.Series(look.reindex(idx).to_numpy(), index=a.index)


def _roll(s: pd.Series, keys: list, win: int, minp: int, how: str) -> pd.Series:
    """Grouped rolling statistic, aligned to `s` (cythonised; a lambda per group took minutes)."""
    r = getattr(s.groupby(keys, sort=False).rolling(win, min_periods=minp), how)()
    return r.reset_index(level=list(range(len(keys))), drop=True).reindex(s.index)


def _zg(s: pd.Series, keys: list) -> pd.Series:
    m = _roll(s, keys, Z_WIN, Z_MIN, "mean")
    sd = _roll(s, keys, Z_WIN, Z_MIN, "std")
    return (s - m) / sd.replace(0, np.nan)


def _derive(a: pd.DataFrame, cash: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    g = a.groupby(["symbol", "slot"], sort=False)
    # ── the trend stance (rule identical to the commodity board), read on the futures returns and,
    # on sessions the stock had no futures, its own cash returns (`_with_cash`) ──
    c = _with_cash(a, cash)
    c = pd.concat([c, _far_bridge(a)[c.columns]], ignore_index=True).sort_values(["symbol", "slot", "trade_date"], kind="stable")
    c = c.reset_index(drop=True)
    kc = [c["symbol"], c["slot"]]
    gc = c.groupby(["symbol", "slot"], sort=False)
    c["mom"] = _roll(c["ret1"], kc, MOM_N, MOM_MIN, "sum")
    c["stale"] = (c["trade_date"] - gc["trade_date"].shift(MOM_N - 1)).dt.days > STALE_DAYS
    c["z"] = _zg(c["mom"], kc)
    c["vol21"] = _roll(c["ret1"], kc, 21, 15, "std")
    c["vol63"] = _roll(c["ret1"], kc, 63, 40, "std")
    c["cash_n"] = _roll(c["is_cash"], kc, CASH_BACK, 1, "sum")
    c = c[c["pid"] >= 0].set_index("pid")
    for col in ("mom", "stale", "z", "vol21", "vol63", "cash_n", "f_since"):
        a[col] = c[col].reindex(a.index).to_numpy()
    a["stale"] = a["stale"].fillna(False).astype(bool)
    a["cash_n"] = a["cash_n"].fillna(0.0)
    # a stock whose last contract settled at this close has left F&O (INOXWIND, 29 Dec 2026): no month is open, so its
    # ALL MONTHS row has no side either
    left_fno = (a["slot"] == "all") & a["expiry"].isna()
    st = np.where(a["z"].isna() | a["stale"] | (a["slot"] == SETTLED) | left_fno, "no data",
                  np.where(a["z"].abs() < DEAD, "flat", np.where(a["z"] > 0, "long", "short")))
    a["stance"] = st
    k = [a["symbol"], a["slot"]]

    # ── open interest against the usual at the same point of the life ──
    lo = np.log(a["oi"].where(a["oi"] > 0))
    a["oi_rel"] = lo - _usual(a.assign(_lo=lo), "_lo")
    a["lraw"] = lo
    # The window: 21 sessions for the whole book; a month's own 21 sessions or its life so far,
    # always THE SAME CONTRACT on both ends (slot 'near' 21 sessions ago was another contract).
    mo = a["slot"] != "all"
    a["oi_w"] = np.where(mo, np.minimum(MOM_N, a["age"]), MOM_N)
    # one contract's rows sit in three slot groups (far, then next, then near): order them by date
    mm = a[mo].sort_values(["symbol", "expiry", "trade_date"])
    for col, out in (("oi_rel", "oi_ex"), ("lraw", "oi_chg")):
        a[out] = np.nan
        gb = a[~mo].groupby("symbol", sort=False)[col]
        a.loc[~mo, out] = a.loc[~mo, col] - gb.shift(MOM_N)
        gc = mm.groupby(["symbol", "expiry"], sort=False)[col]
        lag = pd.Series(np.where(mm["age"] >= MOM_N, gc.shift(MOM_N), gc.transform("first")),
                        index=mm.index)
        a.loc[mm.index, out] = mm[col] - lag
    # the whole book across a stretch out of F&O is not a 21-session change
    # (futures rows only: the cash bridge fills the price across such a gap, not the positions)
    fstale = (a["trade_date"] - g["trade_date"].shift(MOM_N - 1)).dt.days > STALE_DAYS
    a.loc[~mo & fstale, ["oi_ex", "oi_chg"]] = np.nan
    # A month younger than the window holds only money that arrived since it listed: the flow IS
    # its level, judged against the level the previous far / next months held at the same point of
    # the roll cycle.
    # (Against its own listing day it read +210% on RELIANCE Feb: day-one OI is a handful.)
    # Same when the window opens on a book so thin that over 90% of today's positions arrived
    # inside it (a far month's first weeks): a ratio off a handful read 1/80 of usual (TORNTPHARM).
    # And always for the next and far months: a next month's window opens in its far-month weeks,
    # whose thin book swung the excess by e^4 (TORNTPHARM next read 1/80 of usual on +780% raw).
    # Their level against the usual level IS the flow since listing; the near month keeps its own
    # 21 sessions, which open in its liquid next-month weeks.
    young = mo & ((a["slot"] != "near") | (a["age"] < MOM_N) | (a["oi_chg"] > np.log(10)))
    a.loc[young, "oi_ex"] = a.loc[young, "oi_rel"]
    a.loc[mo & (a["age"] < MIN_AGE), ["oi_ex", "oi_chg"]] = np.nan
    # the price leg of the quadrant: the same window's move, on the same contract for a month
    a["mom_w"] = a["mom"]
    a.loc[mo, "mom_w"] = _window_move(a[mo])
    g = a.groupby(["symbol", "slot"], sort=False)
    dp = np.sign(a["mom_w"].fillna(0.0))
    do = np.where(a["oi_ex"].abs() < OI_DEAD, 0.0, np.sign(a["oi_ex"].fillna(0.0)))
    a["oi_label"] = np.select(
        [(dp > 0) & (do > 0), (dp > 0) & (do < 0), (dp < 0) & (do > 0), (dp < 0) & (do < 0),
         (do == 0) & a["oi_ex"].notna()],
        ["long build-up", "short covering", "short build-up", "long unwinding", "as usual"], default="—")
    a.loc[a["oi_ex"].isna() | a["mom_w"].isna(), "oi_label"] = "—"
    a["oi_dir"] = np.select([(a["oi_label"] == "long build-up"), (a["oi_label"] == "short build-up")],
                            [1, -1], default=0)

    # ── this session against this point of the life ──
    prev = a["oi"] - a["d_oi"]
    a["d_oi_pct"] = a["d_oi"] / prev.where(prev > 0)
    dl = np.log(a["oi"].where(a["oi"] > 0) / prev.where(prev > 0))
    a["d_rel"] = dl - _usual(a.assign(_dl=dl), "_dl")
    # ... and against how big that excess usually is at this point of the roll. Unscaled, the near
    # month 'moved more than 95% of days' on 58% of its expiry days and 21% of the two before, the
    # next month on 16% of roll-week days: the roll's own size, not news.
    spread = _usual(a.assign(_ad=a["d_rel"].abs()), "_ad")
    a["d_sc"] = a["d_rel"] / spread.where(spread > 1e-9)
    g = a.groupby(["symbol", "slot"], sort=False)
    a["d_rank"] = g["d_sc"].transform(_trail_rank)
    lt = np.log(a["turn"].where(a["turn"] > 0))
    a["t_rel"] = lt - _usual(a.assign(_lt=lt), "_lt")
    a["turn_z"] = _trail_z(a["t_rel"], k)
    a["t5"] = _roll(a["t_rel"], k, 5, 4, "mean")
    a["turn5_z"] = _trail_z(a["t5"], k)
    return a


def pressure_frame(a: pd.DataFrame) -> pd.DataFrame:
    """Per row: stance, the three trailing features and the realised 10-session survival (NaN
    where the outcome lies past the panel's end, or across a stretch out of F&O)."""
    a = a.sort_values(["symbol", "slot", "trade_date"])
    g = a.groupby(["symbol", "slot"], sort=False, observed=True)
    d = a["stance"].astype(object).map({"long": 1.0, "short": -1.0}).astype("float64")
    span = (a["trade_date"] - g["trade_date"].shift(PRESS_H)).dt.days
    slope = ((a["z"] - g["z"].shift(PRESS_H)) * d).where(span <= STALE_DAYS)
    fut = g["stance"].shift(-PRESS_H)
    fspan = (g["trade_date"].shift(-PRESS_H) - a["trade_date"]).dt.days
    surv = np.where(fut.isna() | (fspan > STALE_DAYS), np.nan, (fut == a["stance"]).astype(float))
    return pd.DataFrame({
        "odate": g["trade_date"].shift(-PRESS_H).values,
        "symbol": a["symbol"].values, "slot": a["slot"].values, "trade_date": a["trade_date"].values,
        "stance": a["stance"].values, "lhead": np.log1p((a["z"].abs() - DEAD).clip(0, 6)).values,
        "slope": slope.values, "oi_back": (a["oi_dir"].fillna(0) * d.fillna(0)).values, "surv": surv},
        index=a.index)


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


def _window_move(m: pd.DataFrame) -> pd.Series:
    """A month's own move over its open-interest window: its own returns only."""
    m = m.sort_values(["symbol", "expiry", "trade_date"])
    return _roll(m["ret1"], [m["symbol"], m["expiry"]], MOM_N, 1, "sum")


def _trail_rank(s: pd.Series) -> pd.Series:
    """|today| against the trailing RANK_N sessions before it (share of them it beats)."""
    v = s.abs().to_numpy(dtype="float64")
    if not len(v):
        return pd.Series(np.nan, index=s.index)
    win = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([np.full(RANK_N, np.nan), v])[:-1], RANK_N)      # row i = the RANK_N before i
    cnt = np.isfinite(win).sum(axis=1)
    with np.errstate(invalid="ignore"):
        less = (win < v[:, None]).sum(axis=1)
    out = np.where((cnt >= RANK_MIN) & np.isfinite(v), less / np.maximum(cnt, 1), np.nan)
    return pd.Series(out, index=s.index)


def _trail_z(s: pd.Series, keys: list) -> pd.Series:
    """Against the trailing 252 sessions BEFORE today (today is not its own baseline)."""
    p = s.groupby(keys, sort=False).shift()
    m = _roll(p, keys, 252, 120, "mean")
    sd = _roll(p, keys, 252, 120, "std")
    return (s - m) / sd.replace(0, np.nan)


# ── measured on NSE (scripts/study_futures_stance.py, 14 Dec 2026, 2022-07..2026-12) ──────
# THE RULE ITSELF EARNS NOTHING HERE. Pooled over 6 indices and ~220 stocks, equal weight, the
# 21-session hold returned -0.4%/yr in excess of its own exposure (t -0.14); 5 and 10-session holds
# the same. Index futures went the OTHER way: -5.7%/yr at t -1.76 (Bank Nifty -8.0% t -2.34, Fin
# Nifty -9.2% t -2.58) -- four series, and the wrong sign for a trend rule. So on this page the
# stance is a DESCRIPTION of which way the month has been moving, never a recommendation; MCX
# commodities are where the same rule had a case (+7.1%/yr t 2.57), and that does not travel.
VERDICT = {"pooled_21": (-1.02, -0.36), "stocks_21": (-0.93, -0.33), "index_21": (-5.57, -1.82),
           "changes_per_yr": 44, "median_run": {"long": 3, "short": 4, "flat": 2},
           "rerun": "2026-12-15 cash bridge (stocks read their cash price on sessions without futures, "
                    "early-2022 now readable): verdict unchanged, still nothing. Cash-only stance vs futures "
                    "stance on 148k stock-days with both: same label 95.3%, z corr 0.995, opposite 0.05%"}

# PRESSURE DOES TRAVEL. Walk-forward (refit each January on everything before it), 146,049 scored
# rows, base survival 61%: AUC 0.688 (headroom alone 0.629), index 0.695, stocks 0.688; every
# year 0.680-0.699. One fit on the all-months rows scores near/next/far as well (0.68-0.69).
# Bands, predicted -> realised survival, median sessions the stance actually had left:
#   near the flip 0.40 -> 0.41, 3 · fading 0.58 -> 0.55, 6 · holding 0.72 -> 0.68, 11 ·
#   firm 0.87 -> 0.84, 16. A few points over-confident at the top, as on MCX.
# AND, AS ON MCX, IT IS DURATION NOT SIZE: the stance's own forward return by quintile, 10
# sessions, %/yr: +4.8 / -0.6 / -2.3 / -3.7 / +2.2. No ordering.
PRESS_WORDS = ((0.50, "fading"), (0.65, "holding"), (0.80, "firm"))
PRESS_FLOOR = "near the flip"
# Re-run 15 Dec with the cash bridge: AUC 0.688 (headroom 0.630), 156,860 scored; bands 0.38->0.40,
# 0.53->0.52, 0.63->0.61, 0.73->0.70, 0.86->0.84 -- unchanged.
# Bands re-measured 15 Dec on the cash-bridge panel (walk-forward, 156,860 rows): predicted ->
# realised, median sessions until the label changes.
PRESS_STUDY = {"auc": 0.688, "auc_head": 0.630, "rows": 156860, "base": 0.612,
               "bands": {"near the flip": (0.40, 0.41, 4), "fading": (0.58, 0.56, 7),
                         "holding": (0.72, 0.69, 11), "firm": (0.87, 0.85, 17)},
               "fwd10_by_quintile": (4.8, -0.6, -2.3, -3.7, 2.2)}

# 'What OI says' is description: price leg and OI leg in one regression, OI leg t -0.30 / +1.01 /
# +1.16 at 5 / 10 / 21 sessions. 'What changed today', episode-counted, re-run 14 Dec on 2026-12-14's
# panel: a turnover day 2 sigma above the usual for that point of the month was followed by a week
# whose move was 1.13x the symbol's normal week against 0.95x otherwise (t +4.85, 4,870 episodes) --
# SIZE; its direction t +1.25, nothing. Volatility already expanding: 1.11x (t +2.22). A 5-day
# turnover run (t +1.48) and open interest's biggest 5% of days (t +1.67, once each day is scaled
# by its usual size at that point of the roll) are NOT measurable: shown as description.
# Audit 14 Dec (renames merged, monthly only): turnover x1.13 t +4.84; stable by era (2022-24 t +3.00,
# 2025-26 t +3.52); 100 within-symbol shuffles max t 1.95; STOCKS ONLY -- index futures had 71
# episodes and t +0.04, so on an index the flag is unmeasured. Cash bridge 15 Dec: t +4.73, same 4,922.
CHANGE_STUDY = {"turn": (1.13, 0.95, 4.84, 4922), "turn_index_t": 0.04, "turn5": (1.10, 0.95, 1.48, 2083),
                "oi_day": (1.04, 0.95, 1.67, 8156), "vol": (1.11, 0.95, 2.22, 1959)}
ROLL_SESSIONS = 5
TURN_Z, OI_HOT, VOL_UP = 2.0, 0.95, 1.3


# ── cache: the panel is ~25 s to build, so it is built once per F&O file and kept on disk ──
def _cache_dir():
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "data" / "futures_stance"
    d.mkdir(parents=True, exist_ok=True)
    return d


SCHEMA = 10      # bump on any change to how the panel is built: a cached file from older code is not reused
_KEEP = ["symbol", "inst", "slot", "trade_date", "expiry", "left", "lf", "age", "ret1", "px", "turn", "vol",
         "oi", "d_oi", "oi_raw", "d_oi_raw", "unit", "settle", "stale", "mom", "z", "stance", "vol21", "vol63",
         "cash_n", "f_since", "oi_rel",
         "oi_ex", "oi_chg", "oi_w", "mom_w", "oi_label", "oi_dir", "d_oi_pct", "d_rank", "turn_z",
         "turn5_z"]
_MEM: dict = {}


def latest_session() -> Optional[date]:
    d = query_dataframe("SELECT MAX(trade_date) d FROM fno_bhavcopy WHERE instrument = 'FUTIDX'", [])
    return None if d.empty or pd.isna(d["d"].iloc[0]) else ob._as_date(d["d"].iloc[0])


def file_stamp(day) -> str:
    """The newest file's identity: its date, row count and open interest, so a re-loaded (corrected)
    file for the same date builds a new panel instead of serving the old one."""
    d = query_dataframe("""SELECT COUNT(*) n, SUM(open_interest) o FROM fno_bhavcopy
                           WHERE trade_date = ? AND instrument IN ('FUTIDX', 'FUTSTK')""", [day])
    n = int(d["n"].iloc[0]) if not d.empty else 0
    o = int(d["o"].iloc[0] or 0) if not d.empty else 0
    # what a correction changes without adding a row: futures and cash prices of the last weeks (the panel carries the
    # stocks' cash returns), the newest session's options, the bonus / split list
    m = query_dataframe(
        """SELECT (SELECT SUM(CAST(ROUND(close_price * 100) AS BIGINT)) + SUM(contracts) + SUM(open_interest) FROM fno_bhavcopy
                    WHERE instrument IN ('FUTIDX', 'FUTSTK') AND trade_date BETWEEN ? AND ?) f,
                  (SELECT COUNT(*) + SUM(CAST(ROUND(close_price * 100) AS BIGINT)) + SUM(CAST(ROUND(prev_close * 100) AS BIGINT))
                     FROM daily_data WHERE series = 'EQ' AND trade_date BETWEEN ? AND ?) c,
                  (SELECT COUNT(*) + SUM(open_interest) FROM fno_bhavcopy WHERE trade_date = ?) x,
                  (SELECT COUNT(*) FROM corp_actions) a""",
        [pd.Timestamp(day).date() - pd.Timedelta(days=45), day] * 2 + [day])
    m = "-".join(f"{int(v) % 1_000_000_007}" if pd.notna(v) else "0" for v in m.iloc[0]) if len(m) else "0"
    # every futures row ever loaded too: a backfilled or repaired OLDER date changes this
    t = query_dataframe("SELECT COUNT(*) n FROM fno_bhavcopy WHERE instrument IN ('FUTIDX', 'FUTSTK')", [])
    tot = int(t["n"].iloc[0]) if not t.empty else 0
    return f"v{SCHEMA}_{pd.Timestamp(day):%Y%m%d}_{n}_{o % 1_000_000:06d}_{tot}_{m}"


def get_panel(end: Optional[date] = None) -> pd.DataFrame:
    """The panel through the newest F&O file. Rows up to any earlier session are exactly what
    that session could have computed (every reading is trailing), so one panel serves the
    back-date picker too."""
    end = end or latest_session()
    if end is None:
        return pd.DataFrame()
    key = file_stamp(end)
    if key in _MEM:
        return _MEM[key]
    f = _cache_dir() / f"panel_{key}.parquet"
    if f.exists():
        try:
            p = pd.read_parquet(f)
        except Exception:                                              # noqa: BLE001 - rebuild
            p = None
    else:
        p = None
    if p is None:
        p, cash = build_panel(end, with_cash=True)
        if p.empty:
            return p
        tmp = _cash_file(key).with_suffix(".tmp")
        cash.to_parquet(tmp, index=False)
        tmp.replace(_cash_file(key))
        p = _compact(p[_KEEP])
        tmp = f.with_suffix(".tmp")
        p.to_parquet(tmp, index=False)
        tmp.replace(f)
        for old in [*_cache_dir().glob("panel_*.parquet"), *_cache_dir().glob("cash_*.parquet")]:
            if old not in (f, _cash_file(key)):
                old.unlink(missing_ok=True)
    _MEM.clear()
    _MEM[key] = p
    return p


def _cash_file(key: str):
    return _cache_dir() / f"cash_{key}.parquet"


_CASH_MEM: dict = {}


def get_cash(end: Optional[date] = None) -> pd.DataFrame:
    """symbol, trade_date, r: the F&O stocks' adjusted cash returns the panel was built with (`_cash`), for a
    basket whose member had no futures yet. Empty if the file is missing: the basket is then futures only."""
    end = end or latest_session()
    empty = pd.DataFrame({"symbol": pd.Series(dtype=object), "trade_date": pd.Series(dtype="datetime64[ns]"),
                          "r": pd.Series(dtype="float64")})
    if end is None:
        return empty
    key = file_stamp(end)
    if key not in _CASH_MEM:
        try:
            c = pd.read_parquet(_cash_file(key))
        except Exception:                                              # noqa: BLE001 - not kept: retried next call
            return empty
        _CASH_MEM.clear()
        _CASH_MEM[key] = c
    return _CASH_MEM[key]


def _compact(p: pd.DataFrame) -> pd.DataFrame:
    """About half the memory: labels as categories, readings as float32 (7 digits is plenty for a
    z-score or a return; open interest stays float64, it runs to 10 digits)."""
    p = p.copy()
    for c in ("symbol", "inst", "slot", "stance", "oi_label"):
        p[c] = p[c].astype("category")
    for c in p.columns:
        if p[c].dtype == "float64" and c not in ("oi", "d_oi", "px"):
            p[c] = p[c].astype("float32")
    return p


def pressure_model(panel: pd.DataFrame, day) -> tuple:
    """(coefficients, rows) fitted on every all-months reading whose 10-session outcome was known
    by `day`. Never borrows a calibration from after the board's date."""
    return pressure_models(panel, [day])[day]


def pressure_models(panel: pd.DataFrame, days) -> dict:
    """{day: pressure_model} for many days, the features worked out once."""
    a = panel[panel["slot"] == "all"]
    cal = np.array(sorted(a["trade_date"].unique()))
    f = pressure_frame(a) if len(a) else None
    if f is not None:                                      # what may teach at all; _fit_on then cuts by date only
        f = f[f["stance"].isin(["long", "short"]) & f[_PRESS_F].notna().all(axis=1) & pd.notna(f["surv"])]
    return {d: _fit_on(f, cal, d) for d in days}


_PRESS_F = ["lhead", "slope", "oi_back"]


def _fit_on(f: pd.DataFrame, cal: np.ndarray, day) -> tuple:
    i = int(np.searchsorted(cal, np.datetime64(ob._day(day)), "right")) - 1
    if i - PRESS_H < 0:
        return None, 0
    cut = cal[i - PRESS_H]
    # the outcome itself must lie on or before the board's day (a symbol with missing sessions
    # reaches its 10th next row later than 10 sessions on)
    tr = f[(f["trade_date"] <= cut) & (f["odate"] <= cal[i])]
    if len(tr) < PRESS_MIN_FIT or tr["surv"].nunique() < 2:
        return None, len(tr)
    b = logit_fit(tr[_PRESS_F].to_numpy(), tr["surv"].to_numpy())
    return (b if np.all(np.isfinite(b)) else None), len(tr)


def press_word(v) -> str:
    if v is None or pd.isna(v):
        return "—"
    w = PRESS_FLOOR
    for edge, x in PRESS_WORDS:
        if v >= edge:
            w = x
    return w


def _tenure(g: pd.DataFrame) -> dict:
    """Current run of the label in one slot's series (sessions, not days)."""
    st = g["stance"].to_numpy()
    cur = st[-1]
    run = len(st) - 1
    while run > 0 and st[run - 1] == cur:
        run -= 1
    after = g["ret1"].iloc[run + 1:].fillna(0.0).to_numpy()
    pnl = float(np.prod(1.0 + after) - 1.0) if len(after) else 0.0
    d = {"long": 1, "short": -1}.get(cur, 0)
    lab = pd.Series(st[st != "no data"])
    lens = lab.groupby((lab != lab.shift()).cumsum()).size()
    lens = lens.iloc[:-1] if len(lens) > 1 else lens
    # the run reaches the start of the record, or a stretch the rule could not read (warm-up,
    # a gap out of F&O): its true start is unknown
    return {"sessions": len(st) - run, "flip": g["trade_date"].iloc[run], "since": pnl,
            "worked": d * pnl if d else np.nan, "censored": run == 0 or st[run - 1] == "no data",
            "median_run": float(lens.median()) if len(lens) else np.nan}


def board(panel: pd.DataFrame, symbol: str, day, model=None) -> pd.DataFrame:
    """One row per slot (all, near, next, far) of `symbol` on `day`: every fact the table prints.

    `model` = pressure_model(panel, day); without it the pressure column is blank."""
    day = ob._day(day)
    s = panel[(panel["symbol"] == symbol) & (panel["trade_date"] <= day)]
    if s.empty or not (s["trade_date"] == day).any():
        return pd.DataFrame()
    rows = []
    today = s[s["trade_date"] == day].set_index("slot")
    for slot in SLOTS:
        if slot not in today.index:
            continue
        g = s[s["slot"] == slot].sort_values("trade_date")
        n = g.iloc[-1]
        ten = _tenure(g)
        f = pressure_frame(g.tail(PRESS_H + 1)).iloc[-1]
        pr = np.nan
        if model is not None and n["stance"] in ("long", "short") and \
                np.all(np.isfinite([f["lhead"], f["slope"], f["oi_back"]])):
            x = np.array([1.0, f["lhead"], f["slope"], f["oi_back"]])
            pr = float(1.0 / (1.0 + np.exp(-np.clip(x @ model, -30, 30))))
        d = {"long": 1, "short": -1}.get(n["stance"], 0)
        agree = ("—" if n["oi_label"] in ("—",) or d == 0 else "neutral" if n["oi_dir"] == 0
                 else "agrees" if n["oi_dir"] == d else "disagrees")
        rows.append({
            "slot": slot, "expiry": n["expiry"], "left": int(n["left"]), "age": int(n["age"]),
            # this SLOT's last 21 sessions, whichever contract held it: the contract's own rows
            # mix its quiet next-month weeks into the near month (25 Nov: Rs 1,372 Cr a day for a
            # near month trading Rs 19,754 Cr)
            "turn_cr": float(g["turn"].tail(MOM_N).median()), "turn_days": int(min(len(g), MOM_N)),
            "oi_raw": n["oi_raw"], "d_oi_raw": n["d_oi_raw"],
            "turn_today": float(n["turn"]), "stance": n["stance"], "z": n["z"], "mom": n["mom"],
            **ten, "pressure": pr, "press_word": press_word(pr),
            "oi_label": n["oi_label"], "oi_agree": agree, "oi_ex": n["oi_ex"], "oi_chg": n["oi_chg"],
            "oi_w": int(n["oi_w"]), "mom_w": n["mom_w"],
            "oi": n["oi"], "d_oi": n["d_oi"], "d_oi_pct": n["d_oi_pct"], "d_rank": n["d_rank"],
            "ret1": n["ret1"], "px": n["px"], "settle": bool(n["settle"]), "unit": bool(n["unit"]),
            "turn_z": n["turn_z"], "turn5_z": n["turn5_z"],
            "vol_ratio": n["vol21"] / n["vol63"] if n["vol63"] and np.isfinite(n["vol63"]) else np.nan,
            "stale": bool(n["stale"]),
            "cash_n": int(n["cash_n"]) if pd.notna(n["cash_n"]) else 0, "f_since": n["f_since"],
        })
    out = pd.DataFrame(rows)
    out["day_word"] = [_day_word(r, out) for r in out.itertuples()]
    out["changed"] = [_changed(r) for r in out.itertuples()]
    return out


# ── the last 5 sessions' positions, and what followed that pattern before ────────────────
# Study 16 Dec 2026 (all months together, Aug 2022 - Dec 2026, 204k stock-days, 4.4k index-days):
# the 5-session price x open-interest pattern does NOT call the next 1-2 sessions. Following it hit
# 47-51% on stocks (no |t| >= 2); 'trend LONG but the last 5 sessions bearish -> short' was right
# 48% of the time on stocks (t -1.0) and 45% on indices; fading the 5-day move 50.4%; the biggest
# 10% of builds: 2 of ~60 cells near t 2, what chance gives. The row is DESCRIPTION, with the odds
# that followed the same pattern up to that date so the reader sees the coin flip, not a call.
LEAN_N = 5                  # sessions the short read looks back over
LEAN_H = 2                  # sessions ahead the odds are counted over
LEAN_PX, LEAN_OI = 0.002, 0.03   # dead zones: 0.2% price, 3% open interest against its usual path
LEAN_GAP_DAYS = 14          # 5 sessions spanning more calendar days than this crossed a gap
LEAN_T = 3.0                # |t| a pattern must reach (date-clustered, vs the same day's other books)
LEAN_SIDE = {"long build-up": 1, "short covering": 1, "short build-up": -1, "long unwinding": -1}


def lean_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """All-months rows with the last-5-session read and the next-2-session outcome.

    r5   price move over the last 5 sessions (chained, roll-free)
    oi5  change of open interest AGAINST ITS USUAL PATH at that point of the roll cycle, 5 sessions
         (raw open interest swells and empties with every expiry; the usual path takes that out)
    q5   the 5-session word; 'quiet' inside the dead zones
    rel  the word against the trend stance that day: 'with' / 'against' / 'no trend'
    up2  1 if the next 2 sessions' move was up, 0 if down, NaN until both are on record"""
    a = panel[panel["slot"] == "all"].sort_values(["symbol", "trade_date"])
    gone = (a["expiry"].isna() & a["settle"].astype(bool)).to_numpy() if "expiry" in a else False     # left F&O at this close
    a = a.reindex(columns=["symbol", "inst", "trade_date", "stance", "ret1", "oi_rel", "oi_raw", "turn", "settle",
                           "vol21"]).copy()                  # vol21 absent (old panel) -> strength blank
    for c in ("symbol", "inst", "stance"):
        a[c] = a[c].astype(object)
    g = a.groupby("symbol", sort=False)
    r = a["ret1"].astype("float64")
    a["r5"] = r.fillna(0.0).groupby(a["symbol"]).transform(lambda s: s.rolling(LEAN_N, min_periods=LEAN_N).sum())
    a.loc[r.groupby(a["symbol"]).transform(lambda s: s.notna().rolling(LEAN_N, min_periods=1).sum()) < LEAN_N - 1,
          "r5"] = np.nan
    a["oi5"] = a["oi_rel"].astype("float64") - g["oi_rel"].shift(LEAN_N).astype("float64")
    # five sessions back must be about a week back: a symbol that re-entered F&O would otherwise
    # compare today's positions with its last row before the gap (COROMANDEL, CUB, Nov 2026)
    gap = (a["trade_date"] - g["trade_date"].shift(LEAN_N)).dt.days > LEAN_GAP_DAYS
    a.loc[gap, ["r5", "oi5"]] = np.nan
    a["d5_raw"] = (a["oi_raw"] - g["oi_raw"].shift(LEAN_N)).where(~gap)
    a["turn5"] = a["turn"].astype("float64").groupby(a["symbol"]).transform(
        lambda s: s.rolling(LEAN_N, min_periods=LEAN_N).mean())
    a["settle5"] = a["settle"].astype(float).groupby(a["symbol"]).transform(
        lambda s: s.rolling(LEAN_N, min_periods=1).max()).astype(bool)
    dp = np.sign(a["r5"].where(a["r5"].abs() > LEAN_PX, 0.0))
    do = np.sign(a["oi5"].where(a["oi5"].abs() > LEAN_OI, 0.0))
    a["q5"] = np.select([(dp > 0) & (do > 0), (dp < 0) & (do > 0), (dp > 0) & (do < 0), (dp < 0) & (do < 0)],
                        ["long build-up", "short build-up", "short covering", "long unwinding"], "quiet")
    a.loc[a["r5"].isna() | a["oi5"].isna() | gone, "q5"] = "—"        # no contract left: no next 1-2 days to read
    side = a["q5"].map(LEAN_SIDE).fillna(0)
    tr = a["stance"].map({"long": 1, "short": -1}).fillna(0)
    a["rel"] = np.where(tr == 0, "no trend", np.where(side == 0, "no side", np.where(side == tr, "with", "against")))
    f1, f2 = g["ret1"].shift(-1).astype("float64"), g["ret1"].shift(-2).astype("float64")
    nxt = f1.fillna(0.0) + f2.fillna(0.0)
    ahead = (g["trade_date"].shift(-LEAN_H) - a["trade_date"]).dt.days
    a["up2"] = np.where((f1.isna() & f2.isna()) | ahead.isna() | (ahead > LEAN_GAP_DAYS), np.nan,
                        (nxt > 0).astype(float))
    # the same day's rate for every book of the kind: market days move all stocks together, so a
    # pattern is judged against its own day, and counted in DAYS, not stock-days
    a["mkt_up2"] = a.groupby(["inst", "trade_date"])["up2"].transform("mean")
    return _lean_strength(a).reset_index(drop=True)


# ── how long the 5-session word lasts (scripts/study_lean_strength.py, pre-registered 21 Dec 2026) ──
# The word reads a ROLLING window: the two oldest sessions leave it over the next two, and their
# moves are known today. So whether '▼ down' still says down in 2 sessions is partly arithmetic.
# Walk-forward by year: index AUC 0.746 (size alone 0.662), stocks 0.721 (0.625); calibrated
# (index pred 0.19/0.44/0.58/0.77 -> held 0.16/0.40/0.60/0.75). Drop-off alone 0.715 / 0.691.
# Run length (0.49) and closing-vs-opening (0.52) add ~nothing. PRICE: next 2 sessions with the
# word 50.2% index / 49.7% stocks, no feature passes |t| 3 with both halves -> DURATION, not direction.
LEAN_F = ["mag", "drop", "run", "close", "oimag", "today"]
LEAN_MIN_FIT = 300
LEAN_STUDY = {"FUTIDX": {"auc": 0.746, "auc_mag": 0.662, "rows": 3690, "base": 0.585, "hit": 0.502},
              "FUTSTK": {"auc": 0.721, "auc_mag": 0.625, "rows": 152273, "base": 0.552, "hit": 0.497}}
LEAN_KIND = {"long build-up": "new longs", "short build-up": "new shorts", "short covering": "shorts closing",
             "long unwinding": "longs closing"}


def _lean_strength(a: pd.DataFrame) -> pd.DataFrame:
    """Per row: the word's side, its run (sessions, first session), the six features and whether the
    same side still shows 2 sessions later (`held2`, NaN until known or across a gap)."""
    g = a.groupby("symbol", sort=False)
    a["side"] = a["q5"].map(LEAN_SIDE).fillna(0).astype(int)
    a.loc[a["q5"] == "—", "side"] = 0
    a["mag"] = a["r5"].abs() / (a["vol21"].astype("float64") * np.sqrt(LEAN_N))
    old = g["ret1"].shift(LEAN_N - 1).astype("float64") + g["ret1"].shift(LEAN_N - 2).astype("float64")
    a["drop"] = (old * a["side"] / a["r5"].abs()).clip(-3, 3)
    brk = (a["side"] != g["side"].shift()) | (a["trade_date"] - g["trade_date"].shift()).dt.days.gt(LEAN_GAP_DAYS) \
        | a["symbol"].ne(a["symbol"].shift())
    run_id = brk.cumsum()
    a["runn"] = a.groupby(run_id).cumcount() + 1
    a["run_from"] = a.groupby(run_id)["trade_date"].transform("first")
    a["run"] = np.log1p(a["runn"])
    a["close"] = a["q5"].isin(["long unwinding", "short covering"]).astype(float)
    a["oimag"] = a["oi5"].abs()
    a["today"] = (a["ret1"].astype("float64") * a["side"] > 0).astype(float)
    s2 = g["side"].shift(-LEAN_H)
    ahead = (g["trade_date"].shift(-LEAN_H) - a["trade_date"]).dt.days
    a["held2"] = np.where(s2.isna() | (ahead > LEAN_GAP_DAYS) | g["q5"].shift(-LEAN_H).eq("—") | (a["side"] == 0),
                          np.nan, (s2 == a["side"]).astype(float))
    return a


def lean_model(lf: pd.DataFrame, day, inst: str):
    """(coefficients, means, sds) fitted on this kind of book's sided rows whose 2-session outcome was
    known by `day`; None when too few. Never borrows from after the board's date."""
    day = pd.Timestamp(ob._day(day))
    cal = np.array(sorted(lf["trade_date"].unique()))
    i = int(np.searchsorted(cal, np.datetime64(day), "right")) - 1
    if i - LEAN_H < 0:
        return None
    tr = lf[(lf["inst"] == inst) & (lf["trade_date"] <= cal[i - LEAN_H]) & lf["held2"].notna()]
    tr = tr.dropna(subset=LEAN_F)
    if len(tr) < LEAN_MIN_FIT or tr["held2"].nunique() < 2:
        return None
    mu, sd = tr[LEAN_F].mean(), tr[LEAN_F].std().replace(0, 1)
    b = logit_fit(((tr[LEAN_F] - mu) / sd).to_numpy(), tr["held2"].to_numpy())
    return (b, mu.to_numpy(), sd.to_numpy()) if np.all(np.isfinite(b)) else None


def lean_press(r: dict, model) -> float:
    """Chance the same side still shows 2 sessions on, for one lean_frame row (dict)."""
    if model is None or not r.get("side"):
        return np.nan
    x = np.array([r.get(c, np.nan) for c in LEAN_F], dtype=float)
    if not np.all(np.isfinite(x)):
        return np.nan
    b, mu, sd = model
    z = np.concatenate([[1.0], (x - mu) / sd])
    return float(1.0 / (1.0 + np.exp(-np.clip(z @ b, -30, 30))))


def lean_odds(lf: pd.DataFrame, day, inst: str, q5: Optional[str], rel: Optional[str]) -> tuple:
    """(share of times the next 2 sessions rose, cases) after the same 5-session word in the same
    relation to the trend, same kind of book (index / stock), using only outcomes known by `day`."""
    day = pd.Timestamp(ob._day(day))
    cal = np.array(sorted(lf["trade_date"].unique()))
    i = int(np.searchsorted(cal, np.datetime64(day), "right")) - 1
    if i - LEAN_H < 0 or q5 in ("—",):
        return np.nan, 0
    cut = cal[i - LEAN_H]
    m = (lf["inst"] == inst) & (lf["trade_date"] <= cut) & lf["up2"].notna()
    if q5 is not None:                       # None = every day of that book type: the usual rate
        m &= lf["q5"] == q5
    if rel in ("with", "against"):
        m &= lf["rel"] == rel
    x = lf.loc[m, "up2"]
    return (float(x.mean()) if len(x) else np.nan), int(len(x))


def lean_test(lf: pd.DataFrame, day, inst: str, q5: str, rel: str) -> tuple:
    """(t, days): does the pattern beat the SAME DAY's other books of its kind, counted per day?
    24,000 stock-days of one pattern are a few hundred market days: a per-case standard error
    called 128 of 212 symbols 'different from usual' on one day. Per-day it is honest."""
    day = pd.Timestamp(ob._day(day))
    cal = np.array(sorted(lf["trade_date"].unique()))
    i = int(np.searchsorted(cal, np.datetime64(day), "right")) - 1
    if i - LEAN_H < 0 or q5 in ("—", None):
        return np.nan, 0
    m = (lf["inst"] == inst) & (lf["q5"] == q5) & (lf["trade_date"] <= cal[i - LEAN_H]) & lf["up2"].notna()
    if rel in ("with", "against"):
        m &= lf["rel"] == rel
    d = (lf.loc[m, "up2"] - lf.loc[m, "mkt_up2"]).groupby(lf.loc[m, "trade_date"]).mean()
    if len(d) < 30 or d.std() == 0:
        return np.nan, int(len(d))
    return float(d.mean() / d.std() * np.sqrt(len(d))), int(len(d))


# ── backtest: what the board said on a past session, and what happened after it ───────────
def session_on_or_before(panel: pd.DataFrame, symbol: str, day) -> Optional[pd.Timestamp]:
    """The symbol's last session on or before `day` (a weekend or holiday picks the one before)."""
    d = panel.loc[(panel["symbol"] == symbol) & (panel["slot"] == "all") & (panel["trade_date"] <= ob._day(day)),
                  "trade_date"]
    return None if d.empty else pd.Timestamp(d.max())


def replay(panel: pd.DataFrame, symbol: str, d0, d1, said: pd.DataFrame) -> pd.DataFrame:
    """For each month row of the board on `d0` (`said` = board(panel, symbol, d0, model)), what the
    same row of the record did over the sessions after d0, up to d1. Uses only rows after d0, never
    feeds anything back into the d0 reading.

    The row FOLLOWS ITS SLOT: 'near' on d0 was the November contract; when that expires the near row
    moves to December, as a trader rolling the near month would. Returns are the slot's own chained
    close-over-close (never across contracts), so a roll adds no fake move.

    Per row:
      after      sessions on record after d0 (<= d1)
      flip_n     sessions until the label changed (1 = the next session), NaN = never by d1
      flip_date, flip_to
      held10     label still the same 10 sessions on: True / False / None (not 10 sessions yet)
      hold_ret   price move from d0's close to the close of the session the label changed (or d1),
                 hold_sig = signed by the d0 side (NaN for FLAT)
      best, worst  the best and worst signed point along that hold (FLAT: raw price)
      r10        price move over the first 10 sessions (NaN if fewer)
      r_end      price move d0 -> d1; st_end the label on d1
      gaps       sessions with no usable return inside the window (a thin month that did not trade,
                 an ex-date): counted as 0
      expiries   contracts the row passed through (a roll at each change)."""
    d0, d1 = pd.Timestamp(ob._day(d0)), pd.Timestamp(ob._day(d1))
    s = panel[(panel["symbol"] == symbol) & (panel["trade_date"] > d0) & (panel["trade_date"] <= d1)]
    out = []
    for r in said.itertuples():
        g = s[s["slot"] == r.slot].sort_values("trade_date")
        st0 = r.stance
        d = {"long": 1.0, "short": -1.0}.get(st0, np.nan)
        lab = g["stance"].astype(object).to_numpy()
        ret = g["ret1"].astype("float64").to_numpy()
        gaps = int(np.isnan(ret).sum())
        ret = np.nan_to_num(ret)
        path = np.cumprod(1.0 + ret) - 1.0 if len(ret) else np.array([])
        n = len(g)
        ch = np.flatnonzero(lab != st0) if st0 != "no data" else np.array([], dtype=int)
        k = int(ch[0]) if len(ch) else None
        end = (k + 1) if k is not None else n             # rows inside the hold, the flip session included
        hold = path[:end]
        sig = hold * (d if np.isfinite(d) else 1.0)
        out.append({
            "slot": r.slot, "stance": st0, "pressure": r.pressure, "press_word": r.press_word,
            "expiry0": r.expiry, "after": n,
            "flip_n": (k + 1) if k is not None else np.nan,
            "flip_date": g["trade_date"].iloc[k] if k is not None else pd.NaT,
            "flip_to": lab[k] if k is not None else None,
            "held10": (None if st0 in ("no data",) or n < PRESS_H else bool(lab[PRESS_H - 1] == st0)),
            "date10": g["trade_date"].iloc[PRESS_H - 1] if n >= PRESS_H else pd.NaT,
            "hold_ret": float(hold[-1]) if len(hold) else np.nan,
            "hold_sig": float(hold[-1] * d) if len(hold) and np.isfinite(d) else np.nan,
            "best": float(sig.max()) if len(sig) else np.nan,
            "worst": float(sig.min()) if len(sig) else np.nan,
            "r10": float(path[PRESS_H - 1]) if n >= PRESS_H else np.nan,
            "r_end": float(path[-1]) if n else np.nan,
            "st_end": lab[-1] if n else None, "end_date": g["trade_date"].iloc[-1] if n else pd.NaT,
            "gaps": gaps, "units": bool(g["unit"].any()) if n else False,
            "expiries": [pd.Timestamp(e) for e in pd.unique(g["expiry"])] if r.slot != "all" else [],
        })
    return pd.DataFrame(out)


def _day_word(r, out: pd.DataFrame) -> str:
    """This session's price x OI word for the row (the page's grid rules: settlement, roll)."""
    from src.analytics import futures_board as fb
    if r.settle:
        return "expiry settlement"
    if r.unit:
        return "units changed"
    if r.slot == "near" and r.d_oi > 0 and out.loc[out["slot"] == "all", "settle"].any():
        return "roll"                        # settlement session: what left the old month opened here
    if r.slot in ("near", "next"):
        near = out[out["slot"] == "near"]
        nxt = out[out["slot"] == "next"]
        if len(near) and len(nxt) and int(near["left"].iloc[0]) <= ROLL_SESSIONS \
                and near["d_oi"].iloc[0] < 0 < nxt["d_oi"].iloc[0]:
            return "roll"
    if not np.isfinite(r.ret1) or not np.isfinite(r.px):
        d_px = np.nan
    else:
        d_px = r.px - r.px / (1.0 + r.ret1)
    w = fb.state_of(d_px, r.d_oi, r.px, r.oi)
    return {"Quiet": "quiet", "Unclear": "side unclear"}.get(w, w.lower())


def _changed(r) -> list:
    """The flags for 'What changed today', strongest-measured first."""
    out = []
    if r.left == 0:
        out.append("the old near month settled today")          # only the whole book gets here: see SETTLED
        # settlement: the settling month's open interest always 'moves more than ever' that day
        return out + [f for f in _size_flags(r) if not f.startswith("open interest")]
    elif r.slot == "near" and r.left <= ROLL_SESSIONS:
        out.append(f"roll week: {r.left} session{'s' if r.left != 1 else ''} left")
    if r.slot != "all" and r.age < MIN_AGE:
        out.append("listed today" if r.age == 0 else f"listed {r.age} session{'s' if r.age > 1 else ''} ago")
    if r.unit:
        out.append("split / bonus / demerger today: no change quoted")
    return out + _size_flags(r)


def _size_flags(r) -> list:
    out = []
    if np.isfinite(r.turn_z) and r.turn_z >= TURN_Z:
        out.append(f"turnover {r.turn_z:.1f}σ above normal for this point of the month")
    if np.isfinite(r.turn5_z) and r.turn5_z >= TURN_Z:
        out.append(f"turnover running {r.turn5_z:.1f}σ high all week")
    # a roll session's open interest moves by the roll itself: its size is calendar, not news
    if np.isfinite(r.d_rank) and r.d_rank >= OI_HOT and not r.settle and getattr(r, "day_word", "") != "roll":
        out.append(f"open interest moved more today than on {r.d_rank:.0%} of days")
    if np.isfinite(r.vol_ratio) and r.vol_ratio >= VOL_UP:
        out.append(f"volatility expanding ({r.vol_ratio:.2f}× its 3-month)")
    return out
