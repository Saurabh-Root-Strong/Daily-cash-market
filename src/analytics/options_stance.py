"""Expiry by expiry: what one index's option positions say, one row per contract (EOD).

Rows, picked from what is listed on the session (never a contract expiring that day: nothing
is left to trade in it):
    week  — the nearest expiry when it is a weekly (Nifty; Bank / Fin / Midcap stopped weeklies
            in Nov 2024). When the nearest IS the month-end, the month row carries it.
    near / next / far — the next three monthly contracts.
    big   — the expiry with the most open interest among the rest (a quarterly such as March),
            so a contract where most of the money sits is never left off.

Each row reads the SAME board the page draws for that contract (options_board.get_board), so
the table and the page below it cannot disagree. `expiry_read` is shared with the study
(scripts/study_options_stance.py): the numbers quoted on the page are measured with this code.

Nothing here is a forecast. "Positions say" is the standard OI reading (who added which
contracts, judged by price and OI together) summed over the last 5 sessions on the 17 strikes
nearest the money; the study measures how often it matched the index to expiry (VERDICT).
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob

SLOTS = ("week", "near", "next", "far", "big")
SLOT_NAME = {"week": "this week", "near": "current month", "next": "next month",
             "far": "far month", "big": "most OI beyond"}
FLOW_N = 5             # sessions of positions the stance sums
FLOW_CUT = 0.15        # |net share| at or over this = a side; under = balanced (pre-registered)
FLOW_MIN = 0.01        # bull + bear under this share of the ladder's OI = too little traded to say
FLOW_LOTS = 500        # ... or under this many contracts over the FLOW_N sessions (Next 50's far book)
RV_N = 21              # sessions of index moves the options' price is set against
STANCE_CHIP = {"bullish": "▲ BULLISH", "bearish": "▼ BEARISH", "balanced": "◆ BALANCED",
               "quiet": "· QUIET", "no data": "—"}


# ATM IV / the index's realised volatility over 21 sessions. NOT "cheap / dear": under recent moves
# the range HELD MORE often (recent swings calm down), the opposite of "cheap, buy them".
IV_WORDS = ((0.85, "under recent moves"), (1.25, "in line"))
IV_TOP = "above recent moves"


def iv_word(q) -> str:
    if q is None or not np.isfinite(q):
        return "—"
    for cut, w in IV_WORDS:
        if q < cut:
            return w
    return IV_TOP


# ── measured (scripts/study_options_stance.py, NSE index options Jan 2022 – 14 Dec 2026,
#    18,533 contract-evenings, 5 indices). Re-run the study and update these if code changes.
STUDY = {
    "stance_hit": (0.507, 0.500, 0.02, 10531),     # to expiry: hit, base rate, t, n reads
    "stance_hit5": (0.513, 0.501, 0.7),            # 5 sessions on
    "inside": {"week": 0.62, "near": 0.58, "next": 0.54, "far": 0.59, "big": 0.61, "all": 0.58},
    "wide": {"week": 1.47, "near": 1.64, "next": 1.66, "far": 1.54, "big": 1.49},   # 80th pct of |move|/straddle
    "wide_wf": (0.83, 0.81, 0.69),                 # walk-forward 2024 / 2025 / 2026: share inside the wide band
    "iv_under_inside": (0.64, 0.57),               # IV/realised < 0.85 vs the rest
    "max_pain": 0.455,                             # last 3 sessions, >0.5% away: moved toward it
}
VERDICT_TEXT = (
    "**Description of the positions, not a call.** Tested with this table's own code on every evening of "
    "Jan 2022 – Dec 2026 (5 indices, every contract shown here): **Positions say** matched the index to expiry "
    f"{STUDY['stance_hit'][0]:.1%} of the time against {STUDY['stance_hit'][1]:.1%} for any guess of the same side "
    f"(t {STUDY['stance_hit'][2]:+.2f}) — a coin flip, on every index and every contract. PCR, its change, skew, "
    "max pain and the walls did not survive either once the index's own recent move was taken out and the two "
    "halves (2022-24, 2025-26) were checked apart. **What holds is the range:** expiry landed inside the "
    f"straddle's range {STUDY['inside']['all']:.0%} of the time, every contract and both halves.")
COLUMN_HELP = {
    "Contract": "Which contracts are rows: **this week** = the nearest expiry when it is a weekly (Nifty; Bank, "
                "Fin and Midcap Nifty stopped weeklies in Nov 2024 — on the week the month ends the current month "
                "row carries it); **current / next / far month** = the next three monthly contracts; **most OI "
                "beyond** = whichever of the rest holds the most open interest (often a quarterly such as March, "
                "or Nifty's next weekly). A contract expiring today is not a row: nothing is left to trade in it. "
                "Click a row to open it below.",
    "Share of OI": "This contract's open interest (calls + puts) as a share of every listed expiry of this index. "
                   "A far month with 1% rests its words on few positions.",
    "Positions say": (
        "The standard OI reading, summed over the **last 5 sessions** on the 17 strikes nearest the money: "
        "contracts helping the index up (call buyers in, call writers out, put writers in, put buyers out) "
        "against contracts pushing it down; each strike-side judged by its own price and OI. Net share ≥ +15% = "
        "BULLISH, ≤ −15% = BEARISH, between = BALANCED; QUIET = too few contracts changed hands to say.\n\n"
        f"**Measured: a coin flip.** To expiry {STUDY['stance_hit'][0]:.1%} right vs {STUDY['stance_hit'][1]:.1%} "
        f"by chance (t {STUDY['stance_hit'][2]:+.2f}); 5 sessions on {STUDY['stance_hit5'][0]:.1%} vs "
        f"{STUDY['stance_hit5'][1]:.1%}. No index and no row type reached t 2. It says who traded, not "
        "where the index goes."),
    "Helping − pushing": "The net share behind the stance: (helping − pushing) ÷ (helping + pushing), over the last "
                         "5 sessions and today alone. Premium falls with time every day, which tilts a single day's "
                         "read; the 5 sessions smooth it.",
    "Range priced to expiry": (
        "The level the options price (from put-call parity) ± the at-the-money straddle: the move the market "
        "pays for, to expiry. **Measured, the one calibrated number here:** expiry landed inside it "
        f"{STUDY['inside']['all']:.0%} of the time (this week {STUDY['inside']['week']:.0%}, current month "
        f"{STUDY['inside']['near']:.0%}, next {STUDY['inside']['next']:.0%}, far {STUDY['inside']['far']:.0%}), "
        "steady in 2022-24 and 2025-26."),
    "Wider range": (
        "The same centre ± the straddle × the multiple that held 8 expiries in 10 for this row type in 2022-26 "
        f"(this week ×{STUDY['wide']['week']}, current ×{STUDY['wide']['near']}, next ×{STUDY['wide']['next']}, "
        f"far ×{STUDY['wide']['far']}). Fixed in advance each year it held {STUDY['wide_wf'][0]:.0%} in 2024, "
        f"{STUDY['wide_wf'][1]:.0%} in 2025 but **{STUDY['wide_wf'][2]:.0%} in 2026**: the index moved more than "
        "the options priced this year. A guide, not a guarantee."),
    "PCR": "Put OI ÷ call OI on this contract, and the previous session's. Measured: no direction once the index's "
           "own recent move is removed — and the textbook reading flips sign between weeklies and monthlies.",
    "Put wall · call wall": "The put strike with the most OI at or below the index, the call strike with the most OI "
                            "at or above it (17 strikes nearest the money). Walls FOLLOW the price (tested on this "
                            "data): where positions sit, not a floor or ceiling.",
    "Max pain": "The settlement level at which option buyers collect least. Measured: in the last 3 sessions, with "
                f"the index more than 0.5% away, it moved toward max pain {STUDY['max_pain']:.0%} of the time — not a magnet.",
    "ATM IV · skew": "Implied volatility at the money, and skew: the out-of-the-money put's IV one expected move "
                     "below minus the call's one expected move above ('puts dearer' = protection bid). Skew "
                     "leaned the right way in 2025-26 (t +2.3) but not 2022-24 (t +0.8): not shown as a call; "
                     "watched.",
    "Options' price vs recent moves": (
        "ATM IV ÷ the index's actual volatility over the last 21 sessions. 'Under recent moves' (< 0.85×) is NOT "
        "'cheap': after such stretches the recent swings calmed and expiry landed inside the range "
        f"{STUDY['iv_under_inside'][0]:.0%} of the time against {STUDY['iv_under_inside'][1]:.0%} otherwise "
        "(both halves). 'Above' (≥ 1.25×) = options price more than the index has been moving."),
}


# ── rows ─────────────────────────────────────────────────────────────────────────────────
def pick_rows(et: pd.DataFrame) -> list:
    """[(slot, expiry), ...] from get_expiry_table's frame (expiry, kind, left, call_oi, put_oi).
    Contracts with no session left (expiring today) are not rows."""
    if et is None or et.empty:
        return []
    live = et[et["left"] >= 1].sort_values("expiry")
    if live.empty:
        return []
    rows = []
    first = live.iloc[0]
    if first["kind"] == "weekly":
        rows.append(("week", first["expiry"]))
    monthly = live.loc[live["kind"] == "monthly", "expiry"].tolist()
    rows += list(zip(("near", "next", "far"), monthly[:3]))
    taken = {e for _, e in rows}
    rest = live[~live["expiry"].isin(taken)]
    tot = rest["call_oi"] + rest["put_oi"]
    if len(rest) and tot.max() > 0:
        rows.append(("big", rest.loc[tot.idxmax(), "expiry"]))
    return rows


# ── one contract, one session ────────────────────────────────────────────────────────────
def ladder_for(live: pd.DataFrame, spot: float, straddle: float, symbol: str, inst: str) -> tuple:
    """(gap, 17 strikes) exactly as get_board picks them: strikes with OI, automatic gap."""
    has = live.groupby("K")["oi"].sum()
    ks = has[has > 0].index.tolist()
    step = ob.listed_step(live["K"], spot, inst == "OPTIDX")
    g = ob.auto_gap(ob.gap_choices(step, symbol), step, spot, straddle, symbol)
    lad = ob.ladder_strikes(ks, float(spot), g) if np.isfinite(spot) else sorted(ks)[:17]
    return g, lad


def _share(st: pd.DataFrame) -> tuple:
    bb = ob.bull_bear(st)
    bull, bear = float(bb["bull"].sum()), float(bb["bear"].sum())
    t = bull + bear
    return (bull - bear) / t if t > 0 else np.nan, bull, bear


def _iv_at(day: pd.DataFrame, k: float) -> tuple:
    """(strike, IV) of the listed strike nearest k that carries an IV."""
    d = day.dropna(subset=["iv"]).drop_duplicates("K")
    if d.empty or not np.isfinite(k):
        return np.nan, np.nan
    r = d.loc[(d["K"] - k).abs().idxmin()]
    return float(r["K"]), float(r["iv"])


def stance_of(flow: float, active: float, lots: float = np.inf) -> str:
    """The pre-registered rule: net share of contracts helping vs pushing over FLOW_N sessions."""
    if not np.isfinite(flow):
        return "no data"
    if not np.isfinite(active) or active < FLOW_MIN or not lots >= FLOW_LOTS:
        return "quiet"
    return "bullish" if flow >= FLOW_CUT else "bearish" if flow <= -FLOW_CUT else "balanced"


def expiry_read(states: pd.DataFrame, summary: pd.DataFrame, ladder: list, day,
                rv: float = np.nan) -> dict:
    """Everything one table row shows for a contract after the close of `day`. `states` =
    apply_states of the chain WITH `iv` (add_iv), any sessions after `day` are ignored, so a
    replay sees only what was known that evening. `rv` = the index's realised volatility (%)."""
    d0 = pd.Timestamp(day).normalize()
    sm = summary[summary["trade_date"] <= d0]
    if sm.empty or sm["trade_date"].iloc[-1] != d0:
        return {}
    now = sm.iloc[-1]
    s = states[(states["trade_date"] <= d0) & states["K"].isin(ladder)]
    today = s[s["trade_date"] == d0]
    spot, F, sdl = float(now["spot"]), float(now["F"]), float(now["straddle"])
    mid = F if np.isfinite(F) else spot
    days = sorted(s["trade_date"].unique())[-FLOW_N:]
    f5, b5, r5 = _share(s[s["trade_date"].isin(days)])
    f1, b1, r1 = _share(today)
    lad_oi = float(today["oi"].sum())
    # contracts that changed hands with a readable side, as a share of the ladder's open
    # interest per session: under FLOW_MIN the "stance" rests on a handful of trades
    active = (b5 + r5) / len(days) / lad_oi if lad_oi > 0 and days else np.nan
    ce, pe = today[today["side"] == "CE"], today[today["side"] == "PE"]
    up, dn = ce[(ce["K"] >= spot) & (ce["oi"] > 0)], pe[(pe["K"] <= spot) & (pe["oi"] > 0)]
    cw = float(up.loc[up["oi"].idxmax(), "K"]) if len(up) else np.nan
    pw = float(dn.loc[dn["oi"].idxmax(), "K"]) if len(dn) else np.nan
    # skew: one expected move either side, out-of-the-money on both (IV is the OTM side's)
    day_all = states[states["trade_date"] == d0]
    kp, ivp = _iv_at(day_all[day_all["K"] < mid], mid - sdl) if np.isfinite(sdl) else (np.nan, np.nan)
    kc, ivc = _iv_at(day_all[day_all["K"] > mid], mid + sdl) if np.isfinite(sdl) else (np.nan, np.nan)
    iv = float(now["atm_iv"]) if "atm_iv" in now and pd.notna(now["atm_iv"]) else np.nan
    co, po = float(now["call_oi"]), float(now["put_oi"])
    return dict(
        day=d0, spot=spot, F=F, left=int(now["left"]), straddle=sdl,
        lo=mid - sdl if np.isfinite(sdl) else np.nan, hi=mid + sdl if np.isfinite(sdl) else np.nan,
        move_pct=100 * sdl / spot if spot and np.isfinite(sdl) else np.nan,
        flow5=f5, bull5=b5, bear5=r5, flow1=f1, bull1=b1, bear1=r1, n_flow=len(days),
        active=active, stance=stance_of(f5, active, b5 + r5),
        pcr=float(now["pcr"]), pcr_prev=float(now["pcr_prev"]), call_oi=co, put_oi=po,
        d_call=float(now["d_call"]), d_put=float(now["d_put"]),
        call_wall=cw, put_wall=pw, max_pain=float(now["max_pain"]),
        wall_pos=(mid - pw) / (cw - pw) if np.isfinite(cw) and np.isfinite(pw) and cw > pw else np.nan,
        iv=iv, skew=ivp - ivc, skew_k=(kp, kc), rv=rv,
        iv_rv=iv / rv if np.isfinite(iv) and np.isfinite(rv) and rv > 0 else np.nan)


def realised_vol(closes: pd.Series, day, n: int = RV_N) -> float:
    """Annualised % volatility of the index's last n daily moves up to `day` (NaN under n-2)."""
    c = closes[closes.index <= pd.Timestamp(day)].tail(n + 1)
    r = np.log(c).diff().dropna()
    return float(r.std(ddof=1) * np.sqrt(ob.TRADING_YEAR) * 100) if len(r) >= n - 2 else np.nan


def board_read(board: dict, rv: float = np.nan) -> dict:
    """expiry_read on a get_board() result (the page's path)."""
    if not board:
        return {}
    st = ob.apply_states(board["chain"])
    return expiry_read(st, board["summary"], board["ladder"], board["day"], rv)


# ── the study (replay every contract's life with the page's own code) ──────────────────────
STUDY_SCHEMA = 1       # bump when expiry_read / the slot rule changes: cached contracts rebuild


def _study_dir():
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "data" / "options_stance"
    p.mkdir(parents=True, exist_ok=True)
    return p


def daily_slots(raw: pd.DataFrame, cal: list) -> pd.DataFrame:
    """Point-in-time slots: for each session, pick_rows on what was listed THAT day (kind from
    that day's listing, sessions left from the exchange calendar)."""
    pos = {d: i for i, d in enumerate(cal)}
    agg = (raw.groupby(["trade_date", "expiry_date", "option_type"])["open_interest"].sum()
           .unstack("option_type").fillna(0.0).reset_index())
    out = []
    for d, g in agg.groupby("trade_date"):
        if d not in pos:
            continue
        ex = [ob._as_date(e) for e in g["expiry_date"]]
        kind = ob.classify_expiries(ex)
        left = [(pos[pd.Timestamp(e)] - pos[d]) if pd.Timestamp(e) in pos
                else ob.sessions_left(d, e) for e in ex]
        et = pd.DataFrame({"expiry": ex, "kind": [kind[e] for e in ex], "left": left,
                           "call_oi": g.get("CE", 0.0).to_numpy(), "put_oi": g.get("PE", 0.0).to_numpy()})
        et = et[(et["call_oi"] + et["put_oi"]) > 0]
        tot = float((et["call_oi"] + et["put_oi"]).sum())
        for slot, e in pick_rows(et):
            r = et[et["expiry"] == e].iloc[0]
            out.append(dict(trade_date=d, expiry=e, slot=slot, kind=r["kind"],
                            oi_share=float(r["call_oi"] + r["put_oi"]) / tot if tot else np.nan))
    return pd.DataFrame(out)


def _one_contract(raw_e: pd.DataFrame, e: date, use: list, symbol: str, spot: pd.DataFrame,
                  cal: list) -> list:
    pos = {d: i for i, d in enumerate(cal)}
    first = raw_e["trade_date"].min()
    ses = [d for d in cal if first <= d <= pd.Timestamp(e)]
    lot = ob.contract_lot(raw_e) or 1
    ch = ob.prepare_chain(raw_e, lot, ses)
    if ch.empty:
        return []
    sm = ob.session_summary(ch, spot, e)
    if sm.empty:
        return []
    n = {d: (pos[pd.Timestamp(e)] - pos[d]) if pd.Timestamp(e) in pos and d in pos else np.nan
         for d in sm["trade_date"]}
    F = dict(zip(sm["trade_date"], sm["F"]))
    T = {d: (v / ob.TRADING_YEAR if v and v > 0 else np.nan) for d, v in n.items()}
    ch = ob.add_iv(ch, F, T)
    iv_atm = ch.merge(sm[["trade_date", "atm"]], left_on=["trade_date", "K"], right_on=["trade_date", "atm"])
    sm["atm_iv"] = sm["trade_date"].map(iv_atm.drop_duplicates("trade_date").set_index("trade_date")["iv"])
    st = ob.apply_states(ch)
    closes = spot["close"]
    rows = []
    for d in use:
        q = sm[sm["trade_date"] == d]
        if q.empty or not np.isfinite(q["spot"].iloc[0]):
            continue
        live = st[st["trade_date"] == d]
        g, lad = ladder_for(live, float(q["spot"].iloc[0]), float(q["straddle"].iloc[0]), symbol, "OPTIDX")
        r = expiry_read(st, sm, lad, d, realised_vol(closes, d))
        if r:
            r.pop("skew_k", None)
            r["lot"] = lot
            rows.append(r)
    return rows


def study_rows(symbol: str, end=None, start="2022-01-01", log=None) -> pd.DataFrame:
    """Every (session, slot) row of one index from `start`, with outcomes: the index close at
    expiry and 1 / 5 sessions later. Finished contracts are cached (they never change)."""
    from src.data.repository import query_dataframe
    end = ob._as_date(end or date.today())
    raw = query_dataframe(
        """SELECT trade_date, expiry_date, strike_price, option_type, close_price, high_price,
                  low_price, contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = 'OPTIDX'
             AND trade_date >= ? AND trade_date <= ?""", [symbol, start, end])
    if raw.empty:
        return pd.DataFrame()
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).astype("datetime64[ns]")
    raw["expiry_date"] = pd.to_datetime(raw["expiry_date"]).astype("datetime64[ns]")
    spot = ob._spot_frame(symbol, pd.Timestamp(start) - pd.Timedelta(days=60), end + pd.Timedelta(days=120))
    cal = list(spot.index)
    slots = daily_slots(raw, [d for d in cal if d <= pd.Timestamp(end)])
    if slots.empty:
        return pd.DataFrame()
    out = []
    by = dict(list(raw.groupby("expiry_date")))
    for e, g in slots.groupby("expiry"):
        done = pd.Timestamp(e) <= pd.Timestamp(end)
        # the start is in the name: a contract replayed from a later start lacks its early sessions
        f = _study_dir() / f"{symbol}_{e:%Y%m%d}_{pd.Timestamp(start):%Y%m%d}_s{STUDY_SCHEMA}.parquet"
        if done and f.exists():
            got = pd.read_parquet(f)
        else:
            got = pd.DataFrame(_one_contract(by[pd.Timestamp(e)], e, sorted(g["trade_date"]), symbol, spot, cal))
            if done and len(got):
                got.to_parquet(f, index=False)
        if log:
            log(f"{symbol} {e} {len(got)}")
        if len(got):
            got = got.merge(g.rename(columns={"trade_date": "day"})[["day", "slot", "kind", "oi_share"]], on="day")
            got["expiry"] = e
            out.append(got)
    if not out:
        return pd.DataFrame()
    a = pd.concat(out, ignore_index=True)
    a["symbol"] = symbol
    pos = {d: i for i, d in enumerate(cal)}
    c = spot["close"]

    def ahead(d, k):
        i = pos.get(d)
        return c.iloc[i + k] if i is not None and i + k < len(cal) and cal[i + k] <= pd.Timestamp(end) else np.nan
    a["c_exp"] = [c.get(pd.Timestamp(e), np.nan) if pd.Timestamp(e) <= pd.Timestamp(end) else np.nan
                  for e in a["expiry"]]
    a["c1"] = [ahead(d, 1) for d in a["day"]]
    a["c5"] = [ahead(d, 5) for d in a["day"]]
    return a


# ── the table ────────────────────────────────────────────────────────────────────────────
def index_table(day, symbol: str, get_board=None, et: Optional[pd.DataFrame] = None,
                closes: Optional[pd.Series] = None) -> pd.DataFrame:
    """One row per picked contract. `get_board` lets the page pass its cached loader."""
    day = ob._as_date(day)
    gb = get_board or (lambda d, s, e: ob.get_board(d, s, e, None))
    if et is None:
        et = ob.get_expiry_table(day, symbol, "OPTIDX")
    rows = pick_rows(et)
    if not rows:
        return pd.DataFrame()
    if closes is None:
        sp = ob._spot_frame(symbol, day - pd.Timedelta(days=60), day)
        closes = sp["close"] if len(sp) else pd.Series(dtype=float)
    rv = realised_vol(closes, day)
    tot = float((et["call_oi"] + et["put_oi"]).sum()) or np.nan
    info = et.set_index("expiry")
    out = []
    for slot, e in rows:
        b = gb(day, symbol, e)
        r = board_read(b, rv) if b else {}
        i = info.loc[e]
        out.append({**r, "slot": slot, "expiry": e, "kind": i["kind"], "left": int(i["left"]),
                    "left_known": bool(i.get("left_known", True)),
                    "oi_share": float(i["call_oi"] + i["put_oi"]) / tot,
                    "lot": b.get("lot") if b else None})
    return pd.DataFrame(out)
