"""
Index Performance — the futures stance table for an index and for the buckets it is made of.

Nifty 50 = Top 10 + Next 10 + Rest 30 (NSE's own Top 10 / Top 20 Equal Weight membership, dated:
index_largecap.index_meta). Stock futures are monthly, so each bucket is read on its NEAR and its
NEXT month.

A BUCKET'S STANCE is the futures board's rule (futures_stance: 21-session move, z against its own
trailing year, ±0.25σ dead band) run on one synthetic series: the bucket's equal-weight average of its
members' own month returns. Equal weight because only the top 10 weights are published (index weights
are NOT recoverable from the tape, index_largecap); the members' own stances are shown beside it as a
count, so a bucket LONG carried by three names is visible as such.

Each month return is a contract's own close over close (futures_stance chains near/next per contract,
so a roll is never a move). Before a stock had futures the panel has no month row: the bucket averages
the members that do, and needs QUORUM of them that day.

The basket is the one in force on the board's date, applied to the whole trailing window (an as-of
basket: what a reader on that date would have averaged). index_meta is dated from Mar 2026 only: an
earlier date reads later membership (the page warns).

Pressure is the stock board's model (fit on all-months rows whose outcome was known by the date),
scored on the bucket's own features; validated on these series in scripts/study_index_stance.py.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_largecap as il
from src.analytics import options_board as ob

SLOTS = ("near", "next")
QUORUM = 0.6            # share of a bucket's members that must have a month return that day
W_QUORUM = 0.6          # weighted bucket: share of its weight that must have a return that day
OI_VOTE = 0.3           # net share of members whose OI word is long / short build-up before the bucket gets one

ALL = "All 50"          # every member, equal weight (the index itself is cap-weighted: its row is above)
# index_meta's base list is NSE's Mar-2026 selection (dated versions from 30 Sep 2026). Before this
# date the basket is a LATER one applied backwards: the page says so.
BASE_FROM = date(2026, 3, 31)

# scripts/study_index_stance.py, 17 Dec 2026, Jan 2023 - Dec 2026, walk-forward (model refit each
# January on the stock/index books known before it, scored on the bucket series):
#   AUC 0.687 on 4,630 bucket readings (base survival 0.61) -- the same as single books (0.688).
#   Top 10 0.71 / Next 10 0.71 / Rest 30 0.64 (the 30-name average is smoothest: least to read).
#   Bands predicted -> realised: near the flip .39->.39, fading .58->.60, holding .72->.69, firm .87->.83.
#   Labels change ~44 times a year, like a single book. near and next month carry the SAME label on
#   97.9% of days (a calendar spread barely moves a 21-session z): the next column is a check, not news.
#   Top 10 near vs the Nifty future: same label 80.9%, opposite 0.6%; Next 10 69.4% / 3.0%; Rest 30
#   70.1% / 3.9%. The trend rule itself is not re-tested here: on NSE futures it earned nothing
#   (futures_stance.VERDICT), so a bucket's stance is description.
STUDY = {"auc": 0.687, "rows": 4630, "base": 0.611,
         "auc_bucket": {"Top 10": 0.71, "Next 10": 0.71, "Rest 30": 0.64},
         "bands": {"near the flip": (0.39, 0.39), "fading": (0.58, 0.60), "holding": (0.72, 0.69),
                   "firm": (0.87, 0.83)},
         "near_eq_next": 0.979, "top10_vs_nifty": (0.809, 0.006)}


# EARLY SIGNS OF A TURN -- scripts/study_index_early_turn.py (+ _robust), 17 Dec 2026. Index futures
# (Nifty, Bank, Fin, Midcap Select), 2022-26, 3,185 index-days in a LONG/SHORT stance, 372 runs.
#  * "Will the label change?" -- PRESSURE IS THE EARLY WARNING. Walk-forward AUC 0.70 pooled; adding
#    any bucket sign (Rest off-side, Top off-side, equal-weight off-side, members' breadth, its 5-day
#    fall, next month off) does NOT raise it (0.695-0.704 vs 0.706; Nifty alone every sign lowers it).
#  * "To FLAT or to the OTHER side?" -- a bucket off the index's side adds a little: the opposite side
#    appeared within 10 sessions +12 pts (Rest off, t +2.35) / +16 pts (equal-weight off, t +2.64),
#    pressure controlled, SE clustered by calendar month; both halves positive but 2025-26 weaker
#    (+0.06 / +0.12); Nifty alone t +1.3 / +1.6; 18 tests, so family-wise NOT confirmed.
#  * PRICE: nothing. Next-10-session move with any sign on: t -1.0..+0.1. After the label actually
#    left LONG/SHORT for FLAT (331 exits), the next 10 sessions went -0.31% against the old side,
#    t -1.58. A turn to FLAT is not a sell signal.
#  * After LONG -> FLAT: back to LONG 49 in 100, on to SHORT 42 in 100; straight LONG -> SHORT 9 in 100.
#  * Same-width lead check: equal-weight off-side in the 5 sessions before caught 67% of next-day exits
#    but was also on before 29% of calm days (exit next day 38% when on vs 21% base) -- the same
#    information pressure already carries.
EARLY_STUDY = {
    # (label changed 10 sessions later, opposite side within 10) by pressure band; Nifty / 4 indices
    "NIFTY": {"near the flip": (0.58, 0.43), "fading": (0.39, 0.21), "holding": (0.32, 0.14), "firm": (0.15, 0.15)},
    "pooled": {"near the flip": (0.66, 0.50), "fading": (0.48, 0.34), "holding": (0.33, 0.25), "firm": (0.17, 0.15)},
    "opp_add": (0.12, 0.16), "flat_then": {"back": 0.49, "other": 0.42, "direct": 0.09},
    "after_exit_10": (-0.31, -1.58),
}

# Futures stance x options "Positions say" on the same contract month (scripts/study_index_fut_opt.py,
# pre-registered 18 Dec 2026): 7,644 index-month-days Jul 2022 - Dec 2026, 5 indices. Bar |t| >= 3 and
# both halves >= 2 (month-clustered). Nothing passed: the options word restates the futures trend.
FO_STUDY = {
    "rows": 7644, "from": "Jul 2022", "to": "Dec 2026",
    "agree": 0.578, "oppose": 0.217,                    # of futures LONG / SHORT days
    "ret5_agree_t": 1.83, "ret10_agree_t": 0.44,        # signed futures return, agree vs balanced
    "held_raw": (0.668, 0.551, 0.453),                  # label same 10 later: agree / balanced / oppose
    "held_t": 1.59,                                     # agree, after lhead / slope / oi_back
    "flat_t": -0.72,                                    # FLAT days: options side -> next 5 sessions
}


# A SECOND CUT, BY OWNER (Bank Nifty only): the same members split into government-owned (PSU) and
# private banks. PSU = the Government of India holds the majority (NSE basic industry "Public Sector
# Bank"); every other bank is private, AU Small Finance Bank included (NSE: "Other Bank"). IDBI is
# government + LIC owned but RBI re-classed it private in 2019 (NSE agrees) -- not in Bank Nifty anyway.
# Ownership of these names has not changed in the F&O record (2022-26), so a fixed set is not
# look-ahead. A new PSU entrant must be added here: owner_unknown() lists Bank Nifty names in neither.
PSU_BANKS = frozenset({"SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "BANKINDIA", "INDIANB", "IOB",
                       "UCOBANK", "CENTRALBK", "MAHABANK", "PSB"})
PVT_BANKS = frozenset({"HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "FEDERALBNK", "AUBANK",
                       "IDFCFIRSTB", "BANDHANBNK", "YESBANK", "RBLBANK", "IDBI", "CUB", "KARURVYSYA"})
OWNER_SPLIT = ("BANKNIFTY",)
PVT, PSU = "Private banks", "PSU banks"

# scripts/study_bank_owner_split.py, fixed before running 22 Dec 2026; Bank Nifty 2022-26, 1,092 sessions.
#   Pressure on the owner buckets: walk-forward AUC 0.705 on 3,098 readings (PSU 0.70, Private 0.71),
#     calibrated (near the flip .40->.39, fading .58->.58, holding .72->.72, firm .87->.85). ~43 label
#     changes a year each; near == next 97.6% of days.
#   vs the Bank Nifty future: Private same label 78.6% / opposite 1.6%; PSU 63.7% / 8.7%.
#   Private and PSU on OPPOSITE sides 12.3% of days (134); the future then read with Private 58%, with
#     PSU 13%, FLAT 29% -- Private is ~80% of the index weight.
#   16 tests (PSU off-side / Private off-side / split x label change, other side within 10, next 5 / 10
#     move; FLAT days: bucket side -> next 5 / 10). Bar |t| >= 3 and both halves >= 2, SE by month.
#     NOTHING PASSED (best: Private off-side -> other side within 10, +16 pts, t +1.8). Description only.
OWNER_STUDY = {"auc": 0.705, "rows": 3098, "pvt_same": 0.786, "pvt_opp": 0.016, "psu_same": 0.637,
               "psu_opp": 0.087, "split": 0.123, "split_n": 134, "split_with": (0.58, 0.13, 0.29),
               "tests": 16, "best_t": 1.80}


# A BUCKET'S OPTIONS (Index Performance, 22 Dec 2026): each member's 'Positions say' net share over 5
# sessions (options_stance, the Options Analysis read), averaged at EQUAL weight like the futures series,
# then the same cut (>= +FLOW_CUT bullish, <= -FLOW_CUT bearish). A member counts only with a real read
# (not QUIET / no data); under OPT_QUORUM of the members reading -> QUIET. Description only: the single
# stock word did not call the stock (options_stance.STUDY_STK) and this average is not tested on its own.
OPT_QUORUM = 0.6


def bucket_options(pos: dict, members: tuple, expiry, weights: Optional[dict] = None) -> dict:
    """{word, flow, n_read, n} for one bucket-month from positions_batch output {(sym, expiry): read}.
    weights: the members' flows averaged by these (a sector's NSE-weighted All row), else equally."""
    from src.analytics.options_stance import FLOW_CUT
    n = len(members)
    if not n or expiry is None or pd.isna(expiry):
        return dict(word="no data", flow=np.nan, n_read=0, n=n)
    e = pd.Timestamp(expiry).date()
    got = [(s, r["flow5"]) for s in members if (r := pos.get((s, e))) and r.get("stance") not in ("quiet", "no data")
           and np.isfinite(r.get("flow5", np.nan))]
    fl = [f for _, f in got]
    if len(fl) < max(2, int(np.ceil(OPT_QUORUM * n))):
        return dict(word="quiet" if any((s, e) in pos for s in members) else "no data", flow=np.nan,
                    n_read=len(fl), n=n)
    ww = [float(weights.get(s, 0.0)) for s, _ in got] if weights else None
    if ww and sum(ww) < W_QUORUM * sum(float(weights.get(s, 0.0)) for s in members):
        return dict(word="quiet", flow=np.nan, n_read=len(fl), n=n)       # the heavyweights did not read
    f = float(np.average(fl, weights=ww)) if ww and sum(ww) > 0 else float(np.mean(fl))
    return dict(word="bullish" if f >= FLOW_CUT else "bearish" if f <= -FLOW_CUT else "balanced", flow=f,
                n_read=len(fl), n=n)


def basket(day, fno_symbol: str = "NIFTY", split: str = "size") -> dict:
    """The basket in force on `day`: index_meta plus an equal-weight 'All 50' of every member.

    split="owner" (Bank Nifty): the same members as Private banks / PSU banks, no 'All' row (the size
    table above it carries that one).

    A sector code (sector_index.SECTORS, 'S_IT' ...): its top F&O members by NSE weight that day, cut on
    the widest weight gaps, with its own 'All k' row (sector_index.meta)."""
    from src.analytics import sector_index as si
    if si.is_sector(fno_symbol):
        return si.meta(fno_symbol, day) if split == "size" else {}
    m = il.index_meta(fno_symbol, pd.Timestamp(day).date())
    if not m:
        return {}
    m = dict(m)
    b = {k: tuple(v) for k, v in m["buckets"].items()}
    allm = tuple(dict.fromkeys(s for v in b.values() for s in v))
    if split == "owner":
        if fno_symbol not in OWNER_SPLIT:
            return {}
        own = {PVT: tuple(s for s in allm if s not in PSU_BANKS), PSU: tuple(s for s in allm if s in PSU_BANKS)}
        m["buckets"] = {k: v for k, v in own.items() if v}
        return m
    b[ALL if fno_symbol == "NIFTY" else f"All {len(allm)}"] = allm
    m["buckets"] = b
    return m


def owner_unknown(day, fno_symbol: str = "BANKNIFTY") -> list:
    """Members in neither owner list: counted as private by basket(), so the page flags them."""
    b = basket(day, fno_symbol)
    allm = dict.fromkeys(s for v in (b.get("buckets") or {}).values() for s in v)
    return [s for s in allm if s not in PSU_BANKS and s not in PVT_BANKS]


def members(day, bucket: str, fno_symbol: str = "NIFTY") -> tuple:
    """A bucket's members by name, from either cut (the owner names never clash with the size ones)."""
    for split in ("size", "owner"):
        got = basket(day, fno_symbol, split).get("buckets", {}).get(bucket)
        if got:
            return tuple(got)
    return ()


def with_cash(p: pd.DataFrame, cash: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Near / next rows `p` plus each stock's adjusted cash return on sessions it had NO futures, and on the
    first session of a stint (no futures close to compare with): the stock-level rule's own stand-in
    (futures_stance._with_cash). Futures returns are never replaced. Added rows carry no open interest or
    turnover (NaN), so they vote on price only."""
    if cash is None or cash.empty or p.empty:
        return p
    p = p.assign(symbol=p["symbol"].astype(str), slot=p["slot"].astype(str), ret1=p["ret1"].astype("float64"))
    end = p["trade_date"].max()
    c = cash.loc[cash["r"].notna() & (cash["trade_date"] <= end), ["symbol", "trade_date", "r"]]
    c = c[c["symbol"].isin(set(p["symbol"]))].assign(symbol=lambda d: d["symbol"].astype(str))
    if c.empty:
        return p
    has = p[["symbol", "trade_date"]].drop_duplicates()
    cal = pd.DatetimeIndex(sorted(set(c["trade_date"]) | set(has["trade_date"])))
    had = set(zip(has["symbol"], cal.get_indexer(has["trade_date"])))
    at = list(zip(c["symbol"], cal.get_indexer(c["trade_date"])))
    fut = np.array([x in had for x in at], dtype=bool)
    start = c[fut & np.array([(s, i - 1) not in had for s, i in at], dtype=bool)]
    if len(start):
        k = p[["symbol", "trade_date"]].merge(start, on=["symbol", "trade_date"], how="left")["r"]
        p["ret1"] = p["ret1"].fillna(pd.Series(k.to_numpy(dtype="float64"), index=p.index))
    gone = c[~fut].rename(columns={"r": "ret1"})
    if gone.empty:
        return p
    add = [gone.assign(slot=s, oi_dir=np.nan, turn=np.nan) for s in SLOTS]
    return pd.concat([p, *add], ignore_index=True)


def bucket_series(panel: pd.DataFrame, members: tuple, slot: str, name: str = "bucket",
                  weights: Optional[dict] = None, cash: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """The bucket's synthetic month series and its stance, every session on record.

    Columns: trade_date, ret1 (mean of members' month returns: equal weight, or `weights` {symbol: w}
    renormalised over the members that have a return that day), n (members with one), oi_dir (net OI
    word of the members, ±1 or 0), mom, z, stance, plus symbol/slot for fs helpers.
    Weighted: also needs W_QUORUM of the total weight present that day (a missing heavyweight is not
    papered over by the small names).
    `cash` (fs.get_cash): returns for a member's sessions before it had futures. They feed the rule; the
    series itself still starts with the first session any member had futures."""
    p = panel[(panel["slot"] == slot) & panel["symbol"].isin(members)]
    if p.empty:
        return pd.DataFrame()
    p = with_cash(p, cash)
    p = p[p["slot"] == slot]
    r = p["ret1"].astype("float64")
    has = r.notna().to_numpy()
    w = (p["symbol"].astype(str).map(weights).astype("float64").fillna(0.0).to_numpy() if weights
         else np.ones(len(p)))
    g = pd.DataFrame({"trade_date": p["trade_date"].to_numpy(), "wr": np.where(has, r.to_numpy() * w, 0.0),
                      "wh": np.where(has, w, 0.0), "has": has,
                      "od": p["oi_dir"].astype("float64").fillna(0).to_numpy(),
                      "live": p["oi_dir"].notna().to_numpy(),
                      "turn": p["turn"].astype("float64").to_numpy()})
    a = g.groupby("trade_date").agg(wr=("wr", "sum"), wh=("wh", "sum"), n=("has", "sum"), od=("od", "sum"),
                                    rows=("live", "sum"), turn=("turn", "sum")).reset_index()
    a["ret1"] = a["wr"] / a["wh"].replace(0, np.nan)
    need = max(2, int(np.ceil(QUORUM * len(members))))
    a.loc[a["n"] < need, "ret1"] = np.nan
    if weights:
        tot = float(sum(weights.get(s, 0.0) for s in members))
        a.loc[a["wh"] < W_QUORUM * tot, "ret1"] = np.nan
    a = a.drop(columns=["wr", "wh"])
    a["oi_dir"] = np.where(a["od"] >= OI_VOTE * a["rows"], 1, np.where(a["od"] <= -OI_VOTE * a["rows"], -1, 0))
    a = a.sort_values("trade_date").reset_index(drop=True)
    a["mom"] = a["ret1"].rolling(fs.MOM_N, min_periods=fs.MOM_MIN).sum()
    a["stale"] = (a["trade_date"] - a["trade_date"].shift(fs.MOM_N - 1)).dt.days > fs.STALE_DAYS
    m = a["mom"].rolling(fs.Z_WIN, min_periods=fs.Z_MIN).mean()
    sd = a["mom"].rolling(fs.Z_WIN, min_periods=fs.Z_MIN).std()
    a["z"] = (a["mom"] - m) / sd.replace(0, np.nan)
    a["stance"] = np.where(a["z"].isna() | a["stale"], "no data",
                           np.where(a["z"].abs() < fs.DEAD, "flat", np.where(a["z"] > 0, "long", "short")))
    a["symbol"], a["slot"] = name, slot
    return a[a["rows"] > 0].drop(columns=["od", "rows"]).reset_index(drop=True)


def _press(s: pd.DataFrame, model) -> float:
    """Pressure for the last row of a bucket series, with the stock board's model."""
    if model is None or s.empty or s["stance"].iloc[-1] not in ("long", "short"):
        return np.nan
    f = fs.pressure_frame(s.tail(fs.PRESS_H + 1)).iloc[-1]
    x = np.array([1.0, f["lhead"], f["slope"], f["oi_back"]])
    if not np.all(np.isfinite(x)):
        return np.nan
    return float(1.0 / (1.0 + np.exp(-np.clip(x @ model, -30, 30))))


def _member_slot(panel: pd.DataFrame, members: tuple, slot: str, day) -> pd.DataFrame:
    """Each member's month row on `day` (expiry, sessions left, stance)."""
    d = panel[(panel["trade_date"] == pd.Timestamp(day)) & (panel["slot"] == slot) & panel["symbol"].isin(members)]
    return d.assign(symbol=d["symbol"].astype(object), stance=d["stance"].astype(object))


def bucket_board(panel: pd.DataFrame, day, model=None, fno_symbol: str = "NIFTY",
                 split: str = "size", only_all: bool = False, cash: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per bucket x month (near, next) on `day`. only_all: just the equal-weight 'All' bucket
    (the F&O sectors overview reads one row per sector)."""
    day = pd.Timestamp(ob._day(day))
    meta = basket(day, fno_symbol, split)
    if only_all:
        meta = {**meta, "buckets": {k: v for k, v in (meta.get("buckets") or {}).items() if k.startswith("All")}}
    allm = {s for v in (meta.get("buckets") or {}).values() for s in v}
    if allm:                     # every step below filters by members: cut the 1M-row panel once
        panel = panel[panel["symbol"].isin(allm) & (panel["trade_date"] <= day)]
        cash = cash[cash["symbol"].isin(allm)] if cash is not None else None
    rows = []
    for bname, mem in (meta.get("buckets") or {}).items():
        mem = tuple(mem)
        wts = (meta.get("cap") or {}).get(bname)
        for slot in SLOTS:
            s = bucket_series(panel, mem, slot, bname, wts, cash)
            r = series_row(s, panel, mem, slot, day, model)
            if not r:
                continue
            turn = (panel[(panel["slot"] == slot) & panel["symbol"].isin(mem) & (panel["trade_date"] <= day)]
                    .groupby("trade_date")["turn"].sum().tail(fs.MOM_N))
            rows.append({"bucket": bname, "slot": slot, **r,
                         "turn_cr": float(turn.median()) if len(turn) else np.nan,
                         "effective": meta.get("effective"), "source": meta.get("source"),
                         "weighted": bool(wts)})
    return pd.DataFrame(rows)


def series_row(s: pd.DataFrame, panel: pd.DataFrame, mem: tuple, slot: str, day: pd.Timestamp, model) -> dict:
    """What a bucket's series (bucket_series) reads on `day`, from its rows up to that day only; {} when it has no
    row that day. One builder for the page's row and for the weekly table's rows (bucket_weekly.py)."""
    s = s[s["trade_date"] <= day] if len(s) else s
    if s.empty or s["trade_date"].iloc[-1] != day:
        return {}
    pr = _press(s, model)
    today = _member_slot(panel, mem, slot, day)
    cnt = today["stance"].value_counts()
    exp = today["expiry"].mode()
    left = today.loc[today["expiry"] == exp.iloc[0], "left"] if len(exp) else pd.Series(dtype=float)
    last = s.iloc[-1]
    return {"members": len(mem), "n_today": int(last["n"]),
            "expiry": exp.iloc[0] if len(exp) else pd.NaT,
            "left": int(left.iloc[0]) if len(left) else -1,
            "stance": last["stance"], "z": float(last["z"]) if pd.notna(last["z"]) else np.nan,
            "mom": float(last["mom"]) if pd.notna(last["mom"]) else np.nan,
            **fs._tenure(s), "pressure": pr, "press_word": fs.press_word(pr),
            "n_long": int(cnt.get("long", 0)), "n_short": int(cnt.get("short", 0)),
            "n_flat": int(cnt.get("flat", 0)), "n_none": int(len(mem) - cnt.get("long", 0)
                                                           - cnt.get("short", 0) - cnt.get("flat", 0))}


def member_board(panel: pd.DataFrame, day, model, members: tuple) -> pd.DataFrame:
    """One row per member stock: its near and next month as the futures board reads them."""
    day = pd.Timestamp(ob._day(day))
    sub = panel[panel["symbol"].isin(members) & (panel["trade_date"] <= day)]
    out = []
    for sym in members:
        b = fs.board(sub, sym, day, model)
        if b.empty:
            out.append({"symbol": sym})
            continue
        r = {"symbol": sym}
        for slot in ("all",) + SLOTS:
            x = b[b["slot"] == slot]
            if x.empty:
                continue
            x = x.iloc[0]
            for c in ("expiry", "left", "turn_cr", "stance", "sessions", "flip", "censored", "pressure",
                      "press_word", "since", "worked", "px", "oi_label", "cash_n"):
                r[f"{slot}_{c}"] = x[c]
        out.append(r)
    return pd.DataFrame(out)


def member_board_then(panel: pd.DataFrame, d0, d1, model, mem: tuple) -> pd.DataFrame:
    """member_board on d0, with each stock's near / next month replayed up to d1 (fs.replay: the row
    follows its slot through a roll, close over close, never across two contracts)."""
    t = member_board(panel, d0, model, mem)
    if t.empty:
        return t
    d0t = pd.Timestamp(ob._day(d0))
    sub = panel[panel["symbol"].isin(mem)]
    extra = []
    for sym in t["symbol"]:
        said = fs.board(sub[sub["trade_date"] <= d0t], sym, d0t, model)
        r = {"symbol": sym}
        if not said.empty:
            rep = fs.replay(sub, sym, d0t, d1, said[said["slot"].isin(SLOTS)])
            for x in rep.itertuples():
                r.update({f"{x.slot}_held10": x.held10, f"{x.slot}_flip_n": x.flip_n,
                          f"{x.slot}_flip_date": x.flip_date, f"{x.slot}_flip_to": x.flip_to,
                          f"{x.slot}_hold_sig": x.hold_sig, f"{x.slot}_hold_ret": x.hold_ret,
                          f"{x.slot}_r_end": x.r_end, f"{x.slot}_st_end": x.st_end,
                          f"{x.slot}_after": x.after})
        extra.append(r)
    return t.merge(pd.DataFrame(extra), on="symbol", how="left")


def bucket_replay(panel: pd.DataFrame, said: pd.DataFrame, d0, d1, fno_symbol: str = "NIFTY",
                  cash: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """What each bucket row of the board on d0 did after it, up to d1 (same basket as d0)."""
    d0, d1 = pd.Timestamp(ob._day(d0)), pd.Timestamp(ob._day(d1))
    out = []
    for r in said.itertuples():
        mem = members(d0, r.bucket, fno_symbol)
        if not mem:
            continue
        s = bucket_series(panel, mem, r.slot, r.bucket, (basket(d0, fno_symbol).get("cap") or {}).get(r.bucket), cash)
        g = s[(s["trade_date"] > d0) & (s["trade_date"] <= d1)]
        lab = g["stance"].to_numpy()
        ret = np.nan_to_num(g["ret1"].to_numpy(dtype="float64"))
        path = np.cumprod(1.0 + ret) - 1.0 if len(ret) else np.array([])
        n = len(g)
        ch = np.flatnonzero(lab != r.stance) if r.stance != "no data" else np.array([], dtype=int)
        k = int(ch[0]) if len(ch) else None
        d = {"long": 1.0, "short": -1.0}.get(r.stance, np.nan)
        end = (k + 1) if k is not None else n
        out.append({
            "bucket": r.bucket, "slot": r.slot, "after": n,
            "held10": None if r.stance == "no data" or n < fs.PRESS_H else bool(lab[fs.PRESS_H - 1] == r.stance),
            "date10": g["trade_date"].iloc[fs.PRESS_H - 1] if n >= fs.PRESS_H else pd.NaT,
            "flip_n": (k + 1) if k is not None else np.nan,
            "flip_date": g["trade_date"].iloc[k] if k is not None else pd.NaT,
            "flip_to": lab[k] if k is not None else None,
            "hold_ret": float(path[end - 1]) if end else np.nan,
            "hold_sig": float(path[end - 1] * d) if end and np.isfinite(d) else np.nan,
            "st_end": lab[-1] if n else None, "r_end": float(path[-1]) if n else np.nan,
        })
    return pd.DataFrame(out)
