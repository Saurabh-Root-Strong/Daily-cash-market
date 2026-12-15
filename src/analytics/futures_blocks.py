"""
Futures sessions ranked — the end-of-day twin of eqbtst's "Rank every block today".

One SESSION of one bucket (Top / Next / Rest of an index, the whole index, the index future
itself, or one stock) is one block. For every stock in it: rupees of futures positions opened or
closed that session (all months together, OI in shares × the near month's close), put in one of
the four kinds by the stock's OWN near-month futures move:

    long build   OI up,   price up       bullish
    short covering OI down, price up     bullish
    short build  OI up,   price down     bearish
    long unwind  OI down, price down     bearish

A move under 0.05% or a month that did not trade on both days cannot be sided: 'unclear'.

Measured before building (scratch study, Jan 2023 – Dec 2026, ~970 sessions, Nifty and Bank
Nifty buckets, the page's OI definition):

* Expiry day is mechanical: the old month settles at the bell instead of being closed, while
  the rolled side opens in the next month. Its |net| is ~3.4× an ordinary session's (Nifty
  Top 10 ₹2,172 vs ₹628 Cr median). It is left out of the yardstick and out of the ranking,
  and named in the caption.
* Yardstick: the median |net| of the bucket's previous 60 non-expiry sessions (30 at least).
  It tracks the next session better than the median of the same sessions-to-expiry in the last
  8 expiries (median miss in log terms 0.63–0.69 against 0.70–0.77), so no stage is used.
* ≥3× happens on 8–12% of sessions per bucket.
* The lean (bullish − bearish rupees) has the index's same-day sign 74–86% of the time and the
  next day's 49–53% (up days 52–53%); rank against the next day +0.01 / −0.05 / +0.02 / +0.01
  (t ≤ 1.4). Sessions at ≥3×: next-day sign 41–57%, next-day range no larger. Description only.

Traps handled here (each pinned by a test):
* a month that expired is not 'closed' the next day (it leaves both sides of the comparison);
  a month listed today counts all its OI as new;
* a stock with no row on the previous session (new to F&O, renamed, file gap) gives no block;
* split / bonus / demerger / rights ex-date: that stock's session is left out (OI in shares and
  the price change units);
* a session after a missing F&O file is not compared across the gap;
* index baskets are DATED (Midcap Select was re-cut on 30 Sep 2026): history uses the basket in
  force each session, matched by POSITION (heavyweights first, tail last).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob
from src.data.repository import query_dataframe

PX_FLOOR = 0.05            # % : a smaller futures move cannot side a position
YARD_N, YARD_MIN = 60, 30  # sessions in the yardstick / fewest it may rest on
SHARP_X = 3.0              # 'unusual' list
TWO_SIDED = 1 / 3          # |bullish − bearish| under this share of the two together = two-sided
MIN_CR = 1.0               # ₹ Cr: smaller sessions are not ranked
COVER_WARN = 0.8           # under this share of the bucket's stocks compared: say so
WINDOWS = ("cycle", 20, 60, 120)
HISTORY_SESSIONS = max(w for w in WINDOWS if w != "cycle") + YARD_N + 5
INDEX_BUCKET = "Index future"

KINDS = ("long build", "short covering", "short build", "long unwind")
BULL, BEAR = KINDS[:2], KINDS[2:]
RANK_TOP = (5, 10, 20, 50)
RANK_BY = {"x": "most unusual for its time (×)", "cr": "most rupees"}
RANK_SIDE = {"both": "both", "bull": "bullish", "bear": "bearish"}

_FLOW_COLS = ["symbol", "trade_date", "d_oi", "cr", "px", "d_px_pct", "kind", "expiry_day", "oi", "vol"]
_SESS_COLS = ["trade_date", *KINDS, "unclear", "net", "added", "closed", "bull", "bear", "lean",
              "moved", "have", "members", "move", "is_expiry", "after_gap", "top"]


# ── pure: rows -> one row per stock-session ──────────────────────────────────────────────
def kind_of(d_oi: float, d_px_pct: float) -> Optional[str]:
    """None when nothing changed; 'unclear' when the price cannot side it."""
    if not d_oi or pd.isna(d_oi):
        return None
    if pd.isna(d_px_pct) or abs(d_px_pct) < PX_FLOOR:
        return "unclear"
    if d_oi > 0:
        return "long build" if d_px_pct > 0 else "short build"
    return "short covering" if d_px_pct > 0 else "long unwind"


def flows_from_rows(raw: pd.DataFrame, sessions, adjusted=frozenset()) -> pd.DataFrame:
    """raw: fno_bhavcopy futures rows [symbol, trade_date, expiry_date, close_price, contracts,
    open_interest] of several symbols. sessions: every session the exchange held (a day in it
    with no row for a symbol breaks that symbol's chain). adjusted: {(symbol, Timestamp)}
    ex-dates. Returns one row per symbol-session that can be compared with the session before."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_FLOW_COLS)
    r = raw.copy()
    for c in ("trade_date", "expiry_date"):
        r[c] = pd.to_datetime(r[c]).astype("datetime64[ns]")
    for c in ("close_price", "contracts", "open_interest"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    r = r[r["expiry_date"] >= r["trade_date"]].drop_duplicates(
        ["symbol", "trade_date", "expiry_date"], keep="last")
    cal = pd.DatetimeIndex(sorted({*pd.to_datetime(list(sessions)), *r["trade_date"]})).astype("datetime64[ns]")
    prev_of = pd.Series(cal[:-1], index=cal[1:])
    r["prev"] = r["trade_date"].map(prev_of)
    have = set(zip(r["symbol"], r["trade_date"]))
    # yesterday's row of the SAME month
    y = r[["symbol", "expiry_date", "trade_date", "close_price", "contracts", "open_interest"]].rename(
        columns={"trade_date": "prev", "close_price": "px0", "contracts": "vol0", "open_interest": "oi0"})
    r = r.merge(y, on=["symbol", "expiry_date", "prev"], how="left")
    ok = [(s, p) in have and (s, d) not in adjusted
          for s, p, d in zip(r["symbol"], r["prev"], r["trade_date"])]
    r = r[np.array(ok, dtype=bool)]
    if r.empty:
        return pd.DataFrame(columns=_FLOW_COLS)
    # a month listed today: all of it is new; one that expired yesterday is in neither side
    r["d_oi"] = r["open_interest"].fillna(0.0) - r["oi0"].fillna(0.0)
    r["expiry_day"] = r["expiry_date"] == r["trade_date"]
    key = ["symbol", "trade_date"]
    tot = r.groupby(key, sort=False).agg(d_oi=("d_oi", "sum"), expiry_day=("expiry_day", "any"),
                                         oi=("open_interest", "sum"), vol=("contracts", "sum"))
    # price: the nearest month that does not expire today (the last listed one if all do)
    r["_live"] = ~r["expiry_day"]
    near = (r.sort_values(["_live", "expiry_date"], ascending=[False, True])
            .drop_duplicates(key, keep="first").set_index(key))
    near = near.reindex(tot.index)
    px = near["close_price"].where(near["close_price"] > 0)
    traded = (near["contracts"] > 0) & (near["vol0"] > 0) & (near["px0"] > 0) & px.notna()
    mv = (100 * (px / near["px0"] - 1)).where(traded)
    f = pd.DataFrame({"d_oi": tot["d_oi"], "cr": tot["d_oi"] * px / 1e7, "px": px, "d_px_pct": mv,
                      "expiry_day": tot["expiry_day"].astype(bool), "oi": tot["oi"],
                      "vol": tot["vol"]}).reset_index()
    f["kind"] = [kind_of(a, b) for a, b in zip(f["d_oi"], f["d_px_pct"])]
    f = f[_FLOW_COLS]
    return f.sort_values(["trade_date", "symbol"]).reset_index(drop=True)


# ── pure: stock-sessions -> one row per bucket-session ───────────────────────────────────
def bucket_sessions(flows: pd.DataFrame, members_on, sessions, missing=()) -> pd.DataFrame:
    """members_on(day) -> list of the bucket's symbols that session. sessions: the days to
    build. One row per session with the four kinds in ₹ Cr (closing kinds negative), the net,
    bullish / bearish sums (positive), lean, stocks compared, equal-weight futures move."""
    miss = {ob._day(m) for m in missing}
    days = [ob._day(x) for x in sessions]
    cal = sorted({*days, *miss})
    after_gap = {b for a, b in zip(cal[:-1], cal[1:]) if a in miss}
    mem = pd.DataFrame([(d, s) for d in days for s in dict.fromkeys(members_on(d))],
                       columns=["trade_date", "symbol"])
    n_mem = mem.groupby("trade_date").size().reindex(days, fill_value=0)
    f = (flows.merge(mem, on=["trade_date", "symbol"]) if len(flows) and len(mem)
         else pd.DataFrame(columns=_FLOW_COLS))
    f = f.assign(kind=f["kind"].fillna("none"))
    part = (f.pivot_table(index="trade_date", columns="kind", values="cr", aggfunc="sum")
            .reindex(index=days, columns=[*KINDS, "unclear"]).fillna(0.0)) if len(f) else         pd.DataFrame(0.0, index=days, columns=[*KINDS, "unclear"])
    mv = f[(f["kind"] != "none") & f["cr"].notna()]
    g = f.groupby("trade_date")
    gm = mv.groupby("trade_date")
    top = (mv.assign(a=mv["cr"].abs()).sort_values(["trade_date", "a"], ascending=[True, False])
           .groupby("trade_date").head(3))
    tops = {d: list(zip(t["symbol"], t["kind"], t["cr"])) for d, t in top.groupby("trade_date")}
    out = part.copy()
    out.index.name = "trade_date"
    out["net"] = gm["cr"].sum().reindex(days).fillna(0.0)
    out["added"] = mv[mv["cr"] > 0].groupby("trade_date")["cr"].sum().reindex(days).fillna(0.0)
    out["closed"] = mv[mv["cr"] < 0].groupby("trade_date")["cr"].sum().reindex(days).fillna(0.0)
    out["bull"] = out["long build"] - out["short covering"]
    out["bear"] = out["short build"] - out["long unwind"]
    out["lean"] = out["bull"] - out["bear"]
    out["moved"] = gm.size().reindex(days, fill_value=0)
    out["have"] = g.size().reindex(days, fill_value=0)
    out["members"] = n_mem.to_numpy()
    out["move"] = g["d_px_pct"].mean().reindex(days) if len(f) else np.nan
    out["is_expiry"] = (g["expiry_day"].any().reindex(days).fillna(False).astype(bool) if len(f)
                        else False)
    out["after_gap"] = [d in after_gap or d in miss for d in days]
    out["top"] = [tops.get(d, []) for d in days]
    out = out.reset_index()
    out.columns.name = None
    for c in ("moved", "have", "members"):
        out[c] = out[c].astype(int)
    return out[_SESS_COLS]


def with_yardstick(sess: pd.DataFrame) -> pd.DataFrame:
    """x = |net| ÷ median |net| of the previous YARD_N ordinary sessions (expiry days, empty
    sessions and those after a file gap are not ordinary) since the bucket last changed its
    number of stocks. Expiry days get no x."""
    s = sess.sort_values("trade_date").reset_index(drop=True).copy()
    ordinary = ~s["is_expiry"] & ~s["after_gap"] & (s["have"] > 0)
    a = s["net"].abs().where(ordinary)
    vals, hist, size = [], [], None
    for v, m in zip(a, s["members"]):
        # a bucket re-cut to another size (Midcap Select 30 Sep 2026: 'Top' 5 -> 2 stocks) is another
        # yardstick: the old median would read the new bucket at 0.2-0.5x for months
        if m > 0 and size is not None and m != size:
            hist = []
        size = m if m > 0 else size
        h = hist[-YARD_N:]
        vals.append(float(np.median(h)) if len(h) >= YARD_MIN else np.nan)
        if np.isfinite(v):
            hist.append(float(v))
    s["typical"] = vals
    s["x"] = np.where(ordinary & (s["typical"] > 0), s["net"].abs() / s["typical"], np.nan)
    return s


def ranked(sess: pd.DataFrame, days, by: str = "x", side: str = "both",
           min_cr: float = MIN_CR) -> pd.DataFrame:
    """The sessions of `days`, best first, rank 1.. Expiry days and sessions after a file gap
    are never ranked (see the module note). by='x' drops sessions with no yardstick. Ties go
    to the newer session."""
    keep = {ob._day(d) for d in days}
    s = sess[sess["trade_date"].isin(keep) & ~sess["is_expiry"] & ~sess["after_gap"]
             & (sess["net"].abs() >= min_cr)]
    if side == "bull":
        s = s[s["lean"] > 0]
    elif side == "bear":
        s = s[s["lean"] < 0]
    if by == "x":
        s = s.dropna(subset=["x"]).sort_values(["x", "trade_date"], ascending=[False, False])
    else:
        s = s.assign(_a=s["net"].abs()).sort_values(["_a", "trade_date"], ascending=[False, False]).drop(columns="_a")
    s = s.reset_index(drop=True)
    s["rank"] = range(1, len(s) + 1)
    return s


def unusual(sess: pd.DataFrame, days) -> pd.DataFrame:
    """Sessions of `days` at SHARP_X or more, newest first: exactly those ranked ≥ SHARP_X."""
    keep = {ob._day(d) for d in days}
    s = sess[sess["trade_date"].isin(keep) & (sess["x"] >= SHARP_X) & (sess["net"].abs() >= MIN_CR)]
    return s.sort_values("trade_date", ascending=False).reset_index(drop=True)


def verdict(bull: float, bear: float) -> tuple:
    """('bullish' | 'bearish' | 'even', two-sided?)."""
    lean, gross = bull - bear, bull + bear
    word = "bullish" if lean > 0 else "bearish" if lean < 0 else "even"
    return word, bool(gross > 0 and abs(lean) < TWO_SIDED * gross)


# ── data access ─────────────────────────────────────────────────────────────────────────
def _baskets(symbol: str, days) -> tuple:
    """(labels as of the last day, {day: [members per position]}). Empty for an index DCM has
    no basket for, and for a stock."""
    from src.analytics.index_largecap import index_meta
    if symbol not in ob.INDEX_NAME:
        return [], {}
    now = index_meta(symbol, ob._as_date(days[-1])) if days else None
    if not now:
        return [], {}
    out, memo = {}, {}
    for d in days:
        m = index_meta(symbol, ob._as_date(d))
        key = id(m["buckets"]) if m else None
        if key not in memo:
            memo[key] = [list(v) for v in m["buckets"].values()] if m else []
        out[ob._day(d)] = memo[key]
    return list(now["buckets"]), out


def _adjusted(symbols, start, end) -> set:
    if not symbols:
        return set()
    ph = ", ".join("?" * len(symbols))
    kinds = ", ".join("?" * len(ob.ADJ_KINDS))
    out = set()
    for sql, par in (
            (f"""SELECT symbol, ex_date d FROM corp_actions WHERE ex_date > ? AND ex_date <= ?
                 AND (kind IN ({kinds}) OR ABS(COALESCE(share_factor, 1) - 1) > 0.001)
                 AND symbol IN ({ph})""", [start, end, *ob.ADJ_KINDS, *symbols]),
            (f"""SELECT symbol, trade_date d FROM daily_data WHERE trade_date > ? AND trade_date <= ?
                 AND series = 'EQ' AND prev_close > 0 AND open_price > 0
                 AND ABS(open_price / prev_close - 1) > {ob.ADJ_JUMP} AND symbol IN ({ph})""",
             [start, end, *symbols])):
        try:
            d = query_dataframe(sql, par)
        except Exception:                                              # noqa: BLE001
            continue
        out |= {(s, ob._day(x)) for s, x in zip(d["symbol"], d["d"]) if pd.notna(x)}
    return out


def get_session_flows(trade_date, symbol: str) -> dict:
    """Everything the ranked box needs for one index (its buckets + its own future) or one
    stock, over the last HISTORY_SESSIONS sessions up to `trade_date`. {} when nothing."""
    day = ob._as_date(trade_date)
    cal = query_dataframe("""SELECT DISTINCT trade_date d FROM index_data WHERE index_name = 'Nifty 50'
                             AND trade_date <= ? ORDER BY 1 DESC LIMIT ?""", [day, HISTORY_SESSIONS + 1])
    sessions = sorted(ob._day(x) for x in cal["d"])
    if not sessions or sessions[-1] != ob._day(day):
        sessions = sorted({*sessions, ob._day(day)})[-(HISTORY_SESSIONS + 1):]
    start = ob._as_date(sessions[0])
    labels, baskets = _baskets(symbol, sessions)
    stocks = sorted({s for v in baskets.values() for mem in v for s in mem})
    is_index = symbol in ob.INDEX_NAME
    if not is_index:
        stocks = [symbol]
    parts = []
    if stocks:
        ph = ", ".join("?" * len(stocks))
        parts.append(query_dataframe(
            f"""SELECT symbol, trade_date, expiry_date, close_price, contracts, open_interest
                FROM fno_bhavcopy WHERE instrument = 'FUTSTK' AND symbol IN ({ph})
                AND trade_date BETWEEN ? AND ?""", [*stocks, start, day]))
    if is_index:
        parts.append(query_dataframe(
            """SELECT symbol, trade_date, expiry_date, close_price, contracts, open_interest
               FROM fno_bhavcopy WHERE instrument = 'FUTIDX' AND symbol = ?
               AND trade_date BETWEEN ? AND ?""", [symbol, start, day]))
    raw = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    if raw.empty:
        return {}
    filed = query_dataframe("""SELECT DISTINCT trade_date d FROM fno_bhavcopy WHERE trade_date BETWEEN ? AND ?
                               AND instrument IN ('FUTIDX', 'FUTSTK')""", [start, day])
    filed = {ob._day(x) for x in filed["d"]}
    missing = [d for d in sessions if d not in filed]
    adjusted = _adjusted(stocks, start, day)
    flows = flows_from_rows(raw, sessions, adjusted)
    return dict(day=day, symbol=symbol, labels=labels, baskets=baskets, flows=flows,
                sessions=[d for d in sessions if d in filed], missing=missing, adjusted=adjusted)


def bucket_frame(data: dict, bucket: str) -> pd.DataFrame:
    """with_yardstick(bucket_sessions(...)) for one choice of the box's Bucket control:
    a basket label, 'All N', INDEX_BUCKET, or the stock itself."""
    flows, sess = data["flows"], data["sessions"]
    labels, baskets = data["labels"], data["baskets"]
    if bucket == INDEX_BUCKET or not labels:
        sym = data["symbol"]
        mem = lambda d: [sym]                                          # noqa: E731
    elif bucket in labels:
        i = labels.index(bucket)
        mem = lambda d: baskets.get(d, [[]] * (i + 1))[i] if i < len(baskets.get(d, [])) else []  # noqa: E731
    else:                                                              # the whole basket
        mem = lambda d: [s for v in baskets.get(d, []) for s in v]     # noqa: E731
    return with_yardstick(bucket_sessions(flows, mem, sess, data["missing"]))


def bucket_split(frames: dict) -> dict:
    """{session: [(label, bullish ₹, bearish ₹), ...]} from {label: bucket_frame(...)}, in the
    labels' order: where a whole-index session's rupees came from."""
    out: dict = {}
    for lbl, f in frames.items():
        for d, bu, be in zip(f["trade_date"], f["bull"], f["bear"]):
            out.setdefault(d, []).append((lbl, float(bu), float(be)))
    return out


def single_words(flows: pd.DataFrame, symbol: str, lot: Optional[int] = None) -> pd.DataFrame:
    """One instrument (an index future, or one stock): per session the futures board's OWN word
    (futures_board.state_of: 'Quiet' under 0.5% of OI, 'Unclear' when the price cannot side it),
    so a line here never contradicts the ALL MONTHS row of the grid above. Also contracts traded
    (the board calls a session thin under 1,000 index / 100 stock contracts). `lot`: the board's
    lot, so its 10-contract 'Quiet' floor means contracts here too (shares when unknown)."""
    from src.analytics import futures_board as fb
    f = flows[flows["symbol"] == symbol]
    if f.empty:
        return pd.DataFrame(columns=["trade_date", "word", "word_lean", "vol", "contracts"])
    px, mv = f["px"], f["d_px_pct"]
    d_px = px - px / (1 + mv / 100)
    size = float(lot or 1)
    words = [fb.state_of(a, b, c, e) for a, b, c, e in zip(d_px, f["d_oi"] / size, px, f["oi"] / size)]
    return pd.DataFrame({"trade_date": f["trade_date"].to_numpy(), "word": words,
                         "word_lean": [fb.lean_of(w) for w in words], "vol": f["vol"].to_numpy(),
                         "contracts": (f["d_oi"] / size).to_numpy() if lot else np.nan})


def all_label(data: dict) -> Optional[str]:
    if not data.get("labels"):
        return None
    last = data["baskets"].get(max(data["baskets"]), []) if data["baskets"] else []
    return f"All {sum(len(m) for m in last)}"
