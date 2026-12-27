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

# ── stocks (same study, OPTSTK): the 40 stocks with the most option contracts in Jan-Jun 2023,
#    monthly contracts Jan 2023 – Dec 2026; contracts living through a split / bonus / demerger /
#    rights left out. Re-run `study_options_stance.py build stk` + `report stk` to update.
STUDY_STK = {
    "stance_hit": (0.513, 0.502, 1.18, 45326),    # to expiry: hit, base rate, t, n reads (halves t +0.05 / +1.55)
    "stance_hit5": (0.491, 0.498, -0.58),         # 5 sessions on
    "inside": {"near": 0.59, "next": 0.58, "far": 0.59, "all": 0.59},
    "inside_halves": (0.61, 0.56),                # 2023-24 / 2025-26
    "wide": {"near": 1.58, "next": 1.63, "far": 1.58},
    "wide_wf": (0.80, 0.80, 0.72),                # walk-forward 2024 / 2025 / 2026
    "iv_under_inside": (0.587, 0.585),            # IV/realised < 0.85 vs the rest: no difference on stocks
    "d_pcr": (2.32, 1.55, 1.71),                  # PCR change -> move to expiry, controlled t: all / halves
    "outside_2x": 0.115,                          # expiries beyond 2x the straddle
    "max_pain": 0.433,
    "n_stocks": 40,
}


def study_for(inst: str) -> dict:
    return STUDY_STK if inst == "OPTSTK" else STUDY


def _stk_verdict(S: dict) -> str:
    return (
        "**Description of the positions, not a call.** Tested with this table's own code on every evening of "
        f"Jan 2023 – Dec 2026 ({S['n_stocks']} liquid F&O stocks, current / next / far month): **Positions say** "
        f"matched the stock to expiry {S['stance_hit'][0]:.1%} of the time against {S['stance_hit'][1]:.1%} for "
        f"any guess of the same side (t {S['stance_hit'][2]:+.2f}); the far month is QUIET or blank almost every "
        "evening (stocks' far books barely trade). PCR, its change, skew, max pain and the walls did not survive the "
        "stock's own recent move and the two halves (2023-24, 2025-26) checked apart. **What holds is the range:** "
        f"expiry landed inside the straddle's range {S['inside']['all']:.0%} of the time — results days and gaps "
        f"included — and beyond twice it {S['outside_2x']:.0%}.")


def _stk_help(S: dict) -> dict:
    h = dict(COLUMN_HELP)
    w = S["wide"]
    h.update({
        "Contract": "Which contracts are rows: **current / next / far month** = the three monthly contracts NSE "
                    "lists on every F&O stock (stocks have no weeklies). A contract expiring today is not a row: on "
                    "expiry day the next two months are read. Click a row to open it below.",
        "Share of OI": "This contract's open interest (calls + puts) as a share of every listed expiry of this "
                       "stock. A stock's far month usually holds under 1%: its words rest on few positions.",
        "Positions say": (
            "The standard OI reading, summed over the **last 5 sessions** on the 17 strikes nearest the money: "
            "contracts helping the stock up (call buyers in, call writers out, put writers in, put buyers out) "
            "against contracts pushing it down. Net share ≥ +15% = BULLISH, ≤ −15% = BEARISH, between = BALANCED; "
            f"QUIET = under {FLOW_LOTS:,} contracts or {FLOW_MIN:.0%} of the book changed hands.\n\n"
            f"**Measured on {S['n_stocks']} stocks:** to expiry {S['stance_hit'][0]:.1%} right vs "
            f"{S['stance_hit'][1]:.1%} by chance (t {S['stance_hit'][2]:+.2f}); 5 sessions on "
            f"{S['stance_hit5'][0]:.1%} vs {S['stance_hit5'][1]:.1%}. It says who traded, not where the stock goes."),
        "Range priced to expiry": (
            "The level the options price (from put-call parity) ± the at-the-money straddle: the move the market "
            f"pays for, to expiry. **Measured:** expiry landed inside it {S['inside']['all']:.0%} of the time "
            f"(current month {S['inside']['near']:.0%}, next {S['inside']['next']:.0%}, far "
            f"{S['inside']['far']:.0%}); {S['inside_halves'][0]:.0%} in 2023-24, {S['inside_halves'][1]:.0%} in "
            "2025-26. A results day inside the window is the usual way out of it."),
        "Wider range": (
            "The same centre ± the straddle × the multiple that held 8 expiries in 10 for this row type on these "
            f"stocks (current ×{w.get('near', np.nan):.2f}, next ×{w.get('next', np.nan):.2f}, far "
            f"×{w.get('far', np.nan):.2f}). Fixed in advance each year it held {S['wide_wf'][0]:.0%} in 2024, "
            f"{S['wide_wf'][1]:.0%} in 2025 but **{S['wide_wf'][2]:.0%} in 2026**: stocks moved more than their "
            "options priced this year. A guide, not a guarantee."),
        "Put wall · call wall": "The put strike with the most OI at or below the price, the call strike with the most "
                                "OI at or above it (17 strikes nearest the money): where positions sit, not a floor "
                                "or ceiling. Stocks with adjusted strikes (412.55) read on the listed ladder.",
        "Max pain": "The settlement level at which option buyers collect least. Measured on these stocks: in the last "
                    f"3 sessions, more than 0.5% away, the stock moved toward it {S['max_pain']:.0%} of the time.",
        "Options' price vs recent moves": (
            "ATM IV ÷ the stock's actual volatility over the last 21 sessions (a split's ex-date jump left out). "
            f"**On stocks it made no difference:** under 0.85× expiry landed inside the range "
            f"{S['iv_under_inside'][0]:.1%} of the time, otherwise {S['iv_under_inside'][1]:.1%} (on indices "
            "'under' held more often; not here). Above 1.25× is common before results."),
        "Before expiry": (
            "Corporate actions with an ex-date before this contract expires, from NSE's announcements: split / "
            "bonus / demerger / rights (NSE adjusts strikes and lot on the ex-date — this row's range and walls "
            "are in today's units), a scheme of arrangement (contracts can be settled early), and a dividend of "
            f"{DIV_FLAG:.0%}+ of the price (the forward drops by it, so puts read dearer and PCR / skew tilt). "
            "Not in this data: results dates and the F&O ban list."),
    })
    h["Helping − pushing"] = h["Helping − pushing"].replace("index", "stock")
    h["PCR"] = ("Put OI ÷ call OI on this contract, and the previous session's. Measured on these stocks: the level "
                "carries no direction once the stock's recent move is removed. The CHANGE leaned with the stock to "
                f"expiry (t +{S['d_pcr'][0]:.1f}) but under 2 in each half (+{S['d_pcr'][1]:.1f} / "
                f"+{S['d_pcr'][2]:.1f}): watched, not a call. A big dividend ahead lifts PCR on its own.")
    h["ATM IV · skew"] = ("Implied volatility at the money, and skew: the out-of-the-money put's IV one expected move "
                          "below minus the call's one expected move above. Measured on these stocks: skew showed no "
                          "lean to expiry (t +0.4). **In a trend, puts getting dearer is NOT a top:** on 28,000 "
                          "stock trend-days (2023-26) a 5-session rise in put skew during a LONG futures trend went "
                          "with the trend LASTING longer (t −4.5; both halves), not ending — hedging into a rise. "
                          "Small (about 2 points on a 39% chance of leaving in 10 sessions). IV rises into results "
                          "and drops after them.")
    return h


def verdict_text(inst: str) -> str:
    return _stk_verdict(STUDY_STK) if inst == "OPTSTK" else VERDICT_TEXT


def column_help(inst: str) -> dict:
    h = dict(_stk_help(STUDY_STK) if inst == "OPTSTK" else COLUMN_HELP)
    L = LEAN_STUDY["OPTSTK" if inst == "OPTSTK" else "OPTIDX"]
    h["Contract"] += (
        "\n\n**next 1–2 days** ("
        + ("stocks list no weeklies" if inst == "OPTSTK" else "indices with no weekly listed: Bank, Fin, Midcap and "
           "Next 50 Nifty — Nifty's week row is its short read") + ") = every month "
        "together over the last 5 sessions, the futures table's short row for options. Its range is the 2-session "
        "move the nearest month's IV prices (IV × √(2/252)); 'Wider' = × the multiple that held 8 in 10.")
    h["Next 2 days, before"] = (
        "Only on the 1–2 day row: how often the next 2 sessions rose after the same word (and the same side of the "
        "5-session price move) before this evening, next to any day. Pooled over "
        f"{L['books']}; only outcomes known that evening. 'Stands out' needs |t| ≥ {LEAN_T:.0f} counted per day"
        + (" against the same day's other stocks" if inst == "OPTSTK" else "") +
        f". Measured {L['n']:,} evenings: nothing did (largest |t| {L['best_t']:.1f}) — the odds show the coin flip, "
        "not a call.")
    return h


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


def _flow(states: pd.DataFrame, ladder: list, d0: pd.Timestamp) -> tuple:
    """The 'Positions say' arithmetic, one place for the full table and the light read:
    (ladder rows to d0, today's, the FLOW_N sessions, (net share, helping, pushing), active)."""
    s = states[(states["trade_date"] <= d0) & states["K"].isin(ladder)]
    today = s[s["trade_date"] == d0]
    days = sorted(s["trade_date"].unique())[-FLOW_N:]
    f5, b5, r5 = _share(s[s["trade_date"].isin(days)])
    lad_oi = float(today["oi"].sum())
    # contracts that changed hands with a readable side, as a share of the ladder's open
    # interest per session: under FLOW_MIN the "stance" rests on a handful of trades
    active = (b5 + r5) / len(days) / lad_oi if lad_oi > 0 and days else np.nan
    return s, today, days, (f5, b5, r5), active


def positions_read(board: dict) -> dict:
    """'Positions say' alone from a board (light or full): {stance, flow5, bull5, bear5, active, left}.
    Same _flow as expiry_read, so it equals the Options Analysis table's word."""
    if not board:
        return {}
    d0 = pd.Timestamp(board["day"]).normalize()
    sm = board["summary"]
    sm = sm[sm["trade_date"] <= d0]
    if sm.empty or sm["trade_date"].iloc[-1] != d0:
        return {}
    _, _, days, (f5, b5, r5), active = _flow(ob.apply_states(board["chain"]), board["ladder"], d0)
    return dict(stance=stance_of(f5, active, b5 + r5), flow5=f5, bull5=b5, bear5=r5, active=active,
                n_flow=len(days), left=int(sm["left"].iloc[-1]))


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
    s, today, days, (f5, b5, r5), active = _flow(states, ladder, d0)
    spot, F, sdl = float(now["spot"]), float(now["F"]), float(now["straddle"])
    mid = F if np.isfinite(F) else spot
    f1, b1, r1 = _share(today)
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


def realised_vol(closes: pd.Series, day, n: int = RV_N, skip=()) -> float:
    """Annualised % volatility of the underlying's last n daily moves up to `day` (NaN under n-2).
    `skip` = sessions whose move is a change of units (a split's ex-date): the raw close halves
    there, and one such day alone would read as 300%+ volatility."""
    c = closes[closes.index <= pd.Timestamp(day)].tail(n + 1)
    r = np.log(c).diff().dropna()
    if len(skip):
        r = r[~r.index.isin(pd.DatetimeIndex(list(skip)))]
    return float(r.std(ddof=1) * np.sqrt(ob.TRADING_YEAR) * 100) if len(r) >= n - 2 else np.nan


# options priced at under a quarter of the stock's recent moves are not a market view: contracts on
# the eve of an unannounced adjustment (TATAMOTORS 13 Oct 2025, demerger: the 660 straddle at Rs 1.50
# on a Rs 660 stock, IV 1.6% vs 30% realised). 1 near row in 64,827 in the study.
BROKEN_IVRV = 0.25


def broken(r) -> bool:
    q = r.get("iv_rv", np.nan) if hasattr(r, "get") else np.nan
    return q is not None and np.isfinite(q) and q < BROKEN_IVRV


DIV_FLAG = 0.01        # a dividend of at least 1% of the price before expiry is named (it moves the forward)


def unit_change_days(symbol: str, start, end) -> set:
    """EVERY session in (start, end] that changes a stock contract's units: corporate actions
    that re-issue strikes / lots (split, bonus, demerger, rights) and, as get_board does, an open
    more than 25% from the previous close (TATAMOTORS' demerger is not in corp_actions)."""
    from src.data.repository import query_dataframe
    if symbol in ob.INDEX_NAME:
        return set()
    marks = ", ".join("?" * len(ob.ADJ_KINDS))
    out = set()
    for sql, par in (
            (f"""SELECT DISTINCT ex_date d FROM corp_actions WHERE symbol = ? AND ex_date > ? AND ex_date <= ?
                 AND (kind IN ({marks}) OR ABS(COALESCE(share_factor, 1) - 1) > 0.001)""",
             [symbol, start, end, *ob.ADJ_KINDS]),
            (f"""SELECT DISTINCT trade_date d FROM daily_data WHERE symbol = ? AND trade_date > ?
                 AND trade_date <= ? AND series = 'EQ' AND prev_close > 0 AND open_price > 0
                 AND ABS(open_price / prev_close - 1) > {ob.ADJ_JUMP}""", [symbol, start, end])):
        try:
            d = query_dataframe(sql, par)
        except Exception:                                              # noqa: BLE001
            continue
        out |= {pd.Timestamp(x).normalize() for x in d["d"] if pd.notna(x)}
    return out


def upcoming_events(symbol: str, day, last_expiry, spot: float) -> pd.DataFrame:
    """Corporate actions with an ex-date after `day` up to the last expiry shown: what will
    change a contract before it expires. corp_actions lists announced ex-dates ahead."""
    from src.data.repository import query_dataframe
    if symbol in ob.INDEX_NAME:
        return pd.DataFrame()
    try:
        d = query_dataframe(
            """SELECT ex_date, kind, subject, dividend, share_factor FROM corp_actions
               WHERE symbol = ? AND ex_date > ? AND ex_date <= ? ORDER BY ex_date""",
            [symbol, ob._as_date(day), ob._as_date(last_expiry)])
    except Exception:                                                  # noqa: BLE001
        return pd.DataFrame()
    if d.empty:
        return d
    d["ex_date"] = [ob._as_date(x) for x in d["ex_date"]]
    unit = d["kind"].isin(ob.ADJ_KINDS) | ((d["share_factor"].fillna(1.0) - 1).abs() > 0.001)
    div = (d["kind"] == "DIVIDEND") & (d["dividend"].fillna(0) >= DIV_FLAG * spot) if spot and np.isfinite(spot) \
        else pd.Series(False, index=d.index)
    d["unit"] = unit
    scheme = d["kind"] == "SCHEME"                    # merger / arrangement: contracts can end early
    return d[unit | div | scheme].reset_index(drop=True)


def event_note(ev: pd.DataFrame, expiry, spot: float) -> str:
    """One short note for a contract: what lands before ITS expiry."""
    if ev is None or ev.empty:
        return ""
    e = ob._as_date(expiry)
    parts = []
    for r in ev[ev["ex_date"] <= e].itertuples():
        if r.unit:
            what = {"SPLIT": "split", "BONUS": "bonus", "DEMERGER": "demerger", "RIGHTS": "rights"}.get(r.kind, "unit change")
            f = f" ×{r.share_factor:g}" if r.share_factor and abs(r.share_factor - 1) > 0.001 else ""
            parts.append(f"{what}{f} ex {r.ex_date:%d %b}: strikes & lot adjusted")
        elif r.kind == "SCHEME":
            parts.append(f"scheme ex {r.ex_date:%d %b}: may settle early")
        else:
            parts.append(f"dividend ₹{r.dividend:g} ({r.dividend / spot:.1%}) ex {r.ex_date:%d %b}")
    return " · ".join(parts)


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
                  cal: list, inst: str = "OPTIDX", skip=()) -> list:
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
        g, lad = ladder_for(live, float(q["spot"].iloc[0]), float(q["straddle"].iloc[0]), symbol, inst)
        r = expiry_read(st, sm, lad, d, realised_vol(closes, d, skip=skip))
        if r:
            r.pop("skew_k", None)
            r["lot"] = lot
            rows.append(r)
    return rows


def study_rows(symbol: str, end=None, start="2022-01-01", log=None, inst: str = "OPTIDX") -> pd.DataFrame:
    """Every (session, slot) row of one index or stock from `start`, with outcomes: the close at
    expiry and 1 / 5 sessions later. Finished contracts are cached (they never change).

    A stock contract whose life holds a change of units (split, bonus, demerger, rights) is left
    out: NSE re-issues its strikes and lot mid-life, so its OI changes and premiums are not one
    series. An outcome that crosses a change of units is blanked (the raw closes are in two units)."""
    from src.data.repository import query_dataframe
    end = ob._as_date(end or date.today())
    raw = query_dataframe(
        """SELECT trade_date, expiry_date, strike_price, option_type, close_price, high_price,
                  low_price, contracts, value_lacs, open_interest, chg_in_oi
           FROM fno_bhavcopy WHERE symbol = ? AND instrument = ?
             AND trade_date >= ? AND trade_date <= ?""", [symbol, inst, start, end])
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
    units = sorted(unit_change_days(symbol, pd.Timestamp(start) - pd.Timedelta(days=60),
                                    end + pd.Timedelta(days=120)))
    for e, g in slots.groupby("expiry"):
        done = pd.Timestamp(e) <= pd.Timestamp(end)
        life = by[pd.Timestamp(e)]["trade_date"]
        if any(life.min() < u <= pd.Timestamp(e) for u in units):
            if log:
                log(f"{symbol} {e} skipped: change of units inside its life")
            continue
        # the start is in the name: a contract replayed from a later start lacks its early sessions
        f = _study_dir() / f"{symbol}_{e:%Y%m%d}_{pd.Timestamp(start):%Y%m%d}_s{STUDY_SCHEMA}.parquet"
        if done and f.exists():
            got = pd.read_parquet(f)
        else:
            got = pd.DataFrame(_one_contract(by[pd.Timestamp(e)], e, sorted(g["trade_date"]), symbol, spot, cal,
                                             inst, units))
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

    def crosses(d, t):
        return any(pd.Timestamp(d) < u <= pd.Timestamp(t) for u in units)

    def ahead(d, k):
        i = pos.get(d)
        ok = i is not None and i + k < len(cal) and cal[i + k] <= pd.Timestamp(end)
        return c.iloc[i + k] if ok and not crosses(d, cal[i + k]) else np.nan
    a["c_exp"] = [c.get(pd.Timestamp(e), np.nan) if pd.Timestamp(e) <= pd.Timestamp(end) and not crosses(d, e)
                  else np.nan for d, e in zip(a["day"], a["expiry"])]
    a["c1"] = [ahead(d, 1) for d in a["day"]]
    a["c5"] = [ahead(d, 5) for d in a["day"]]
    a["inst"] = inst
    return a


# ── the table ────────────────────────────────────────────────────────────────────────────
def contract_table(day, symbol: str, inst: str = "OPTIDX", get_board=None,
                   et: Optional[pd.DataFrame] = None, closes: Optional[pd.Series] = None) -> pd.DataFrame:
    """One row per picked contract of an index or a stock. `get_board` lets the page pass its
    cached loader. Stock rows also carry `event` (a split / bonus / big dividend before that
    contract's expiry) and `adjusted` (a change of units inside the board's window)."""
    day = ob._as_date(day)
    gb = get_board or (lambda d, s, e: ob.get_board(d, s, e, None))
    if et is None:
        et = ob.get_expiry_table(day, symbol, inst)
    rows = pick_rows(et)
    if not rows:
        return pd.DataFrame()
    if closes is None:
        sp = ob._spot_frame(symbol, day - pd.Timedelta(days=60), day)
        closes = sp["close"] if len(sp) else pd.Series(dtype=float)
    skip = unit_change_days(symbol, day - pd.Timedelta(days=60), day)
    rv = realised_vol(closes, day, skip=skip)
    tot = float((et["call_oi"] + et["put_oi"]).sum()) or np.nan
    info = et.set_index("expiry")
    spot = float(closes.iloc[-1]) if len(closes) else np.nan
    ev = upcoming_events(symbol, day, max(e for _, e in rows), spot)
    out = []
    for slot, e in rows:
        b = gb(day, symbol, e)
        r = board_read(b, rv) if b else {}
        i = info.loc[e]
        out.append({**r, "slot": slot, "expiry": e, "kind": i["kind"], "left": int(i["left"]),
                    "left_known": bool(i.get("left_known", True)),
                    "oi_share": float(i["call_oi"] + i["put_oi"]) / tot,
                    "lot": b.get("lot") if b else None,
                    "adjusted": b.get("adjusted") if b else None,
                    "event": event_note(ev, e, r.get("spot", spot) if r else spot)})
    return pd.DataFrame(out)


# ── next 1-2 days: the whole book's last 5 sessions (the futures table's second row) ─────────
# Only on books with no weekly listed: Nifty's weekly row IS its short read. Pre-registered
# 16 Dec 2026 before any outcome was looked at (scripts/study_options_stance.py lean).
LEAN_N = 5                 # sessions read (= FLOW_N)
LEAN_H = 2                 # sessions ahead the odds count
LEAN_PX = 0.005            # |5-session price move| under this = flat
LEAN_GAP_DAYS = 14         # a 2-session outcome spanning more calendar days crossed a gap
LEAN_T = 3.0               # |t| a pattern must reach (per day, vs the same day's other books)
LEAN_SIDE = {"bullish": 1, "bearish": -1}


def book_read(rows: pd.DataFrame) -> dict:
    """The whole book over the last 5 sessions from per-contract reads (expiry_read rows of ONE
    symbol-day): contracts helping vs pushing summed across every contract read."""
    r = rows.dropna(subset=["bull5", "bear5"])
    if r.empty:
        return dict(flow=np.nan, active=np.nan, lots=0.0, word="no data")
    b, s = float(r["bull5"].sum()), float(r["bear5"].sum())
    t = b + s
    flow = (b - s) / t if t > 0 else np.nan
    # each contract's ladder OI per session, back from its own `active`
    lad = ((r["bull5"] + r["bear5"]) / r["n_flow"].clip(lower=1) / r["active"]).replace([np.inf, -np.inf], np.nan)
    act = t / float(r["n_flow"].max() or 1) / float(lad.sum()) if lad.notna().any() and lad.sum() > 0 else np.nan
    return dict(flow=flow, active=act, lots=t, word=stance_of(flow, act, t))


def lean_rel(word: str, r5: float) -> str:
    side = LEAN_SIDE.get(word, 0)
    if not side:
        return "no side"
    if not np.isfinite(r5):
        return "—"
    if abs(r5) < LEAN_PX:
        return "price flat"
    return "with price" if np.sign(r5) == side else "against price"


def iv_move(iv: float, n: int = LEAN_H) -> float:
    """The n-session move (fraction) the at-the-money IV prices: IV × sqrt(n / trading year)."""
    return iv / 100 * np.sqrt(n / ob.TRADING_YEAR) if iv is not None and np.isfinite(iv) else np.nan


def lean_frame(rows: pd.DataFrame, inst: str) -> pd.DataFrame:
    """One row per symbol-day from study rows: the book word, its relation to the 5-session price
    move, the 2-session IV move, and the outcome (next 2 sessions up?). Weekly-listed days left out."""
    rows = rows.copy()
    rows["day"] = pd.to_datetime(rows["day"])
    # every day up to an index's LAST weekly row is weekly-era: a weekly was listed even on the
    # month-end days no weekly became a row (Fin / Midcap Nifty, Nov 2024)
    last_wk = rows[rows["kind"] == "weekly"].groupby("symbol")["day"].max()
    wk = rows["day"] <= rows["symbol"].map(last_wk).fillna(pd.Timestamp.min)
    rows = rows[~wk & (rows["symbol"] != "NIFTY")]       # Nifty's weekly row is its short read
    out = []
    for (sym, d), g in rows.groupby(["symbol", "day"], sort=True):
        br = book_read(g)
        near = g.sort_values("left")
        near = near[near["left"] >= 3] if (near["left"] >= 3).any() else near
        out.append(dict(symbol=sym, day=d, spot=float(g["spot"].iloc[0]), **br,
                        iv=float(near["iv"].iloc[0]) if len(near) else np.nan,
                        settle5=bool((g["left"] < LEAN_N).any())))
    a = pd.DataFrame(out).sort_values(["symbol", "day"]).reset_index(drop=True)
    a["inst"] = inst
    units = {s: unit_change_days(s, a["day"].min() - pd.Timedelta(days=30), a["day"].max())
             for s in a["symbol"].unique()} if inst == "OPTSTK" else {}
    g = a.groupby("symbol", sort=False)
    back, ahead = g["day"].shift(LEAN_N), g["day"].shift(-LEAN_H)
    a["r5"] = a["spot"] / g["spot"].shift(LEAN_N) - 1
    a.loc[(a["day"] - back).dt.days > 3 * LEAN_GAP_DAYS / 2, "r5"] = np.nan
    a["r2"] = g["spot"].shift(-LEAN_H) / a["spot"] - 1
    a.loc[(ahead - a["day"]).dt.days > LEAN_GAP_DAYS, "r2"] = np.nan
    for s, us in units.items():
        for u in us:                                   # a move across a split is two units
            m = a["symbol"] == s
            a.loc[m & (back < u) & (a["day"] >= u), "r5"] = np.nan
            a.loc[m & (a["day"] < u) & (ahead >= u), "r2"] = np.nan
    a["rel"] = [lean_rel(w, r) for w, r in zip(a["word"], a["r5"])]
    a["up2"] = np.where(a["r2"].notna(), (a["r2"] > 0).astype(float), np.nan)
    a["iv2"] = [iv_move(v) for v in a["iv"]]
    a["mkt_up2"] = a.groupby("day")["up2"].transform("mean")
    return a


def _cut(lf: pd.DataFrame, day) -> Optional[pd.Timestamp]:
    """Last session whose 2-session outcome was known on the evening of `day`."""
    cal = np.array(sorted(lf["day"].unique()))
    i = int(np.searchsorted(cal, np.datetime64(pd.Timestamp(day)), "right")) - 1 - LEAN_H
    return pd.Timestamp(cal[i]) if i >= 0 else None


def lean_odds(lf: pd.DataFrame, day, word: Optional[str], rel: Optional[str]) -> tuple:
    """(share of times the next 2 sessions rose, cases) after the same word in the same relation
    to price; word None = every day (the usual rate). Only outcomes known by `day`."""
    cut = _cut(lf, day)
    if cut is None or word in ("—", "no data"):
        return np.nan, 0
    m = (lf["day"] <= cut) & lf["up2"].notna()
    if word is not None:
        m &= lf["word"] == word
    if rel in ("with price", "against price", "price flat"):
        m &= lf["rel"] == rel
    x = lf.loc[m, "up2"]
    return (float(x.mean()) if len(x) else np.nan), int(len(x))


def lean_test(lf: pd.DataFrame, day, word: str, rel: Optional[str]) -> tuple:
    """(t, days): the pattern against the SAME DAY's other books, counted per day (stocks move
    together on market days: thousands of stock-days are a few hundred independent days)."""
    cut = _cut(lf, day)
    if cut is None or word in ("—", "no data", None):
        return np.nan, 0
    m = (lf["day"] <= cut) & lf["up2"].notna() & (lf["word"] == word)
    if rel in ("with price", "against price", "price flat"):
        m &= lf["rel"] == rel
    # stocks: against the same day's other stocks; indices (4 books a day) against their usual rate
    ref = lf.loc[m, "mkt_up2"] if (lf["inst"] == "OPTSTK").all() else \
        float(lf.loc[(lf["day"] <= cut) & lf["up2"].notna(), "up2"].mean())
    d = (lf.loc[m, "up2"] - ref).groupby(lf.loc[m, "day"]).mean()
    if len(d) < 30 or d.std() == 0:
        return np.nan, int(len(d))
    return float(d.mean() / d.std() * np.sqrt(len(d))), int(len(d))


def lean_file(inst: str):
    return _study_dir() / f"lean_{'stk' if inst == 'OPTSTK' else 'idx'}.parquet"


# measured 16 Dec 2026 (study_options_stance.py lean): index = Bank / Fin / Midcap / Next 50 on days
# with no weekly listed, 2,193 days; stocks = the 40-stock panel, 37,603 stock-days on 973 days.
LEAN_STUDY = {
    "OPTIDX": dict(n=2187, base=0.545, best_t=0.7, with_price=0.48, inside=0.71, wide=1.23,
                   wf={2025: 0.83, 2026: 0.79}, books="Bank, Fin, Midcap and Next 50 Nifty after their weeklies "
                   "ended (Nov 2024; Next 50 from Apr 2024)", years="2024-26"),
    "OPTSTK": dict(n=37603, base=0.514, best_t=1.8, with_price=0.67, inside=0.73, wide=1.18,
                   wf={2024: 0.78, 2025: 0.79, 2026: 0.77}, books="40 liquid F&O stocks", years="2023-26"),
}


def _expired_lately(symbol: str, inst: str, day, closes: pd.Series) -> bool:
    """A contract of this book settled within the last LEAN_N sessions (today included): the read
    window holds the roll into the month that is now nearest, and the settled month's flows are gone."""
    from src.data.repository import query_dataframe
    if len(closes) < 1:
        return False
    start = closes.index[-min(LEAN_N, len(closes))]
    try:
        d = query_dataframe("""SELECT MAX(expiry_date) e FROM fno_bhavcopy WHERE symbol = ? AND instrument = ?
                               AND trade_date >= ? AND trade_date <= ? AND expiry_date <= ?""",
                            [symbol, inst, start.date(), day, day])
    except Exception:                                                  # noqa: BLE001
        return False
    e = d["e"].iat[0] if len(d) else None
    return e is not None and pd.notna(e) and pd.Timestamp(e) >= start


def lean_applies(et: pd.DataFrame) -> bool:
    """The short row shows on books with no weekly listed (stocks, and indices other than Nifty
    since Nov 2024). With a weekly, the week row is already the short read."""
    if et is None or et.empty:
        return False
    return not (et.loc[et["left"] >= 1, "kind"] == "weekly").any()


def lean_read(day, symbol: str, inst: str, t: pd.DataFrame, lf: Optional[pd.DataFrame] = None,
              closes: Optional[pd.Series] = None) -> dict:
    """The page's 'next 1-2 days' row from the table's own contract reads `t` (contract_table)."""
    day = ob._as_date(day)
    if t is None or t.empty or "bull5" not in t:
        return {}
    br = book_read(t)
    if closes is None:
        sp = ob._spot_frame(symbol, day - pd.Timedelta(days=30), day)
        closes = sp["close"] if len(sp) else pd.Series(dtype=float)
    c = closes[closes.index <= pd.Timestamp(day)]
    r5 = float(c.iloc[-1] / c.iloc[-1 - LEAN_N] - 1) if len(c) > LEAN_N else np.nan
    if len(c) > LEAN_N:
        u = unit_change_days(symbol, c.index[-1 - LEAN_N], c.index[-1])
        if u or (c.index[-1] - c.index[-1 - LEAN_N]).days > 3 * LEAN_GAP_DAYS / 2:
            r5 = np.nan                                        # a split / a gap: not one price series
    rel = lean_rel(br["word"], r5)
    near = t.sort_values("left")
    near = near[near["left"] >= 3] if (near["left"] >= 3).any() else near
    iv = float(near["iv"].iloc[0]) if len(near) and "iv" in near else np.nan
    if len(near) and "iv_rv" in near and broken(near.iloc[0]):
        iv = np.nan                                            # no range off prices that are not a view
    spot = float(c.iloc[-1]) if len(c) else float(t["spot"].dropna().iloc[0]) if t["spot"].notna().any() else np.nan
    mv = iv_move(iv)
    S = LEAN_STUDY["OPTSTK" if inst == "OPTSTK" else "OPTIDX"]
    co, po = float(t["call_oi"].sum()), float(t["put_oi"].sum())
    out = dict(br, r5=r5, rel=rel, iv=iv, spot=spot, move=mv,
               lo=spot * (1 - mv), hi=spot * (1 + mv), wlo=spot * (1 - S["wide"] * mv), whi=spot * (1 + S["wide"] * mv),
               pcr=po / co if co > 0 else np.nan, settle=bool((t["left"] < LEAN_N).any()) or _expired_lately(
                   symbol, inst, day, c),
               up=np.nan, n=0, up_all=np.nan, t=np.nan, days=0, through=None, unit_soon=None)
    ev = upcoming_events(symbol, day, day + pd.Timedelta(days=6), spot)     # ~ the next 2-4 sessions
    if len(ev) and ev["unit"].any():
        out["unit_soon"] = ev.loc[ev["unit"], "ex_date"].iloc[0]
    if lf is not None and len(lf) and br["word"] not in ("no data",):
        out["up"], out["n"] = lean_odds(lf, day, br["word"], rel if rel in ("with price", "against price", "price flat") else None)
        out["up_all"], _ = lean_odds(lf, day, None, None)
        if br["word"] in LEAN_SIDE or br["word"] in ("balanced", "quiet"):
            out["t"], out["days"] = lean_test(lf, day, br["word"], rel if rel in ("with price", "against price", "price flat") else None)
        out["through"] = _cut(lf, day)
    return out


def index_table(day, symbol: str, get_board=None, et: Optional[pd.DataFrame] = None,
                closes: Optional[pd.Series] = None) -> pd.DataFrame:
    return contract_table(day, symbol, "OPTIDX", get_board, et, closes)


# ── how long the options word has stood, and how long it tends to last (index options) ──────────
# scripts/study_options_pressure.py, 23 Dec 2026: Nifty, Bank, Fin, Midcap Select 2022-26. Chance the
# word is the SAME OPT_PRESS_H sessions later. 5 and 10 sessions out were a coin flip (AUC 0.50 /
# 0.49: the word sums 5 sessions, so by then none of today's window is left) -- hence 2.
# One logistic fit per calendar year, on outcomes known before that 1 January: a back date is scored
# with what was known then. [constant, past the line, side of the sessions that stay, their share]
OPT_PRESS_H = 2
OPT_PRESS_COEF = {2023: (0.364, -0.040, 1.926, -0.778), 2024: (0.159, 0.459, 1.805, -0.785),
                  2025: (0.132, 0.258, 1.933, -0.752), 2026: (-0.186, 0.338, 2.162, -0.480),
                  2027: (-0.247, 0.487, 2.218, -0.473)}
OPT_PRESS_STUDY = dict(auc=0.73, auc_5=0.50, auc_10=0.49, rows=10184, days=982, base=0.63,
                       years=(0.69, 0.69, 0.77, 0.76),        # 2023 / 24 / 25 / 26
                       bands=(("80% +", 88), ("65–80%", 74), ("50–65%", 56), ("under 50%", 35)))


def opt_pressure(year: int, word: str, bull5: float, bear5: float, bull_keep: float, bear_keep: float) -> float:
    """Chance a BULLISH / BEARISH word is the same OPT_PRESS_H sessions on. `keep` = contracts of the
    newest FLOW_N - OPT_PRESS_H sessions, the ones still inside the window by then."""
    side, tot = LEAN_SIDE.get(word), bull5 + bear5
    if not side or year < min(OPT_PRESS_COEF) or not tot > 0 or not np.isfinite(bull_keep + bear_keep):
        return np.nan
    kt = bull_keep + bear_keep
    a, head, keep, part = OPT_PRESS_COEF[min(year, max(OPT_PRESS_COEF))]
    z = (a + head * (side * (bull5 - bear5) / tot - FLOW_CUT)
         + keep * (side * (bull_keep - bear_keep) / kt if kt > 0 else 0.0) + part * min(kt / tot, 1.0))
    return float(1 / (1 + np.exp(-z)))


class _Replay:
    """One index's contracts read on past sessions, each contract's board loaded once."""

    def __init__(self, day, symbol: str, inst: str, get_board, sessions: list):
        self.day, self.symbol, self.inst, self.gb = pd.Timestamp(day), symbol, inst, get_board
        self.sessions, self._b, self._r = sessions, {}, {}

    def _board(self, e):
        if e not in self._b:
            # a contract settled since: its board as of its last evening with something left to trade
            last = max((d for d in self.sessions if d < pd.Timestamp(e)), default=None)
            b = self.gb(ob._as_date(last), self.symbol, e) if last is not None else None
            self._b[e] = None if not b else (ob.apply_states(b["chain"]), b["summary"].set_index("trade_date"))
        return self._b[e]

    def first(self, e):
        b = self._board(e)
        return None if b is None else b[0]["trade_date"].min()

    def read(self, e, d) -> dict | None:
        """expiry_read's position fields for contract e after the close of d (that day's own ladder)."""
        if (e, d) not in self._r:
            b, out = self._board(e), None
            if b is not None and d in b[1].index and np.isfinite(b[1].at[d, "spot"]):
                stt, sm = b
                live = stt[stt["trade_date"] == d]
                _, lad = ladder_for(live, float(sm.at[d, "spot"]), float(sm.at[d, "straddle"]), self.symbol, self.inst)
                _, today, days, (f5, b5, r5), active = _flow(stt, lad, d)
                _, b1, r1 = _share(today)
                out = dict(stance=stance_of(f5, active, b5 + r5), bull5=b5, bear5=r5, bull1=b1, bear1=r1,
                           n_flow=len(days), active=active)
            self._r[(e, d)] = out
        return self._r[(e, d)]


def _tenure(read, days: list, floor) -> dict:
    """{word, n, since, cut, p} from read(session) -> {stance, bull5, bear5, bull1, bear1} | None; `days` =
    sessions newest first. cut = the run reaches `floor` or a session with no read: older than shown."""
    now = read(days[0])
    if not now or now["stance"] == "no data":
        return {}
    n, cut = 1, False
    for d in days[1:]:
        if floor is not None and d < floor:
            cut = True
            break
        r = read(d)
        if not r or r["stance"] == "no data":
            cut = floor is not None    # born inside the window: its first read, not a cut
            break
        if r["stance"] != now["stance"]:
            break
        n += 1
    else:
        cut = True
    k = FLOW_N - OPT_PRESS_H
    last = [read(d) for d in days[:k]]
    keep = [sum(r[c] for r in last) if len(last) == k and all(last) else np.nan for c in ("bull1", "bear1")]
    return dict(word=now["stance"], n=n, since=days[n - 1], cut=cut,
                p=opt_pressure(days[0].year, now["stance"], now["bull5"], now["bear5"], *keep))


def options_tenure(day, symbol: str, t: pd.DataFrame, get_board=None, inst: str = "OPTIDX") -> dict:
    """How long each 'Positions say' word has stood and its chance of standing OPT_PRESS_H more sessions:
    {expiry Timestamp: {word, n, since, cut, p}, "all": the whole book}. `t` = contract_table of `day`.

    A contract is followed by its expiry; the book is every contract that was a row on each past evening
    (daily_slots), so months settled since count on the days they were read. No p for a contract that
    settles within OPT_PRESS_H sessions."""
    from src.data.repository import query_dataframe
    if t is None or t.empty or "bull5" not in t:
        return {}
    day = ob._as_date(day)
    d0 = pd.Timestamp(day)
    start = (d0 - pd.Timedelta(days=ob.LOOKBACK_DAYS)).date()
    oi = query_dataframe(
        """SELECT trade_date, expiry_date, option_type, SUM(open_interest) AS open_interest FROM fno_bhavcopy
           WHERE symbol = ? AND instrument = ? AND trade_date BETWEEN ? AND ?
           GROUP BY trade_date, expiry_date, option_type""", [symbol, inst, start, day])
    if oi.empty:
        return {}
    oi["trade_date"] = pd.to_datetime(oi["trade_date"]).astype("datetime64[ns]")
    ses = sorted(oi["trade_date"].unique())
    ses = [pd.Timestamp(d) for d in ses]
    if ses[-1] != d0:
        return {}
    rp = _Replay(day, symbol, inst, get_board or (lambda d, s, e: ob.get_board(d, s, e, None)), ses)
    back = ses[::-1]
    # a window that starts mid-life has fewer than FLOW_N sessions to sum on its first days
    edge = ses[FLOW_N - 1] if len(ses) >= FLOW_N else ses[0]
    out = {}
    for r in t.dropna(subset=["bull5"]).itertuples():
        e = ob._as_date(r.expiry)
        f = rp.first(e)
        if f is None:
            continue
        floor = edge if f <= ses[1] else None               # listed before the window, or born inside it
        q = _tenure(lambda d, e=e: rp.read(e, d), back, floor)
        if q:
            if r.left <= OPT_PRESS_H:
                q["p"] = np.nan
            out[pd.Timestamp(e).normalize()] = q
    slots = daily_slots(oi, ses)
    by = {pd.Timestamp(d): list(dict.fromkeys(g["expiry"])) for d, g in slots.groupby("trade_date")}
    seen = {}

    def book(d):
        if d not in seen:
            rows = pd.DataFrame([x for x in (rp.read(ob._as_date(e), d) for e in by.get(d, [])) if x])
            seen[d] = None if rows.empty else dict(
                stance=book_read(rows)["word"], **{c: float(rows[c].sum()) for c in ("bull5", "bear5", "bull1", "bear1")})
        return seen[d]
    q = _tenure(book, back, edge)
    if q:
        out["all"] = q
    return out


# ── 'Positions say' for many stocks at once (Index Performance's member tables) ───────────────
POS_WIN = 30           # sessions of rows read: covers contract_lot's 20-session pool and the 5-session flow


def positions_batch(day, want: dict, inst: str = "OPTSTK") -> dict:
    """{(symbol, expiry date): positions_read} for want = {symbol: [expiry, ...]} on one day (positions_days)."""
    day = ob._as_date(day)
    return positions_days({day: want}, inst).get(day, {})


def positions_days(want: dict, inst: str = "OPTSTK", counts: bool = True) -> dict:
    """{day: {(symbol, expiry date): positions_read}} for want = {day: {symbol: [expiry, ...]}}: many days, one read.

    get_board's own steps (prepare_chain, the ladder from the day's spot and straddle, contract_lot,
    a change of units starting the read) on a POS_WIN-session window instead of 100 days: the
    5-session flow and the lot come out the same (tests/test_options_positions.py checks against
    contract_table). Nothing after a day is used for that day. A contract expiring on the day is not read
    (the Options table drops it too).

    counts=False leaves out bull5 / bear5 (contracts, which need every contract's lot on every day): the same words
    and net shares in half the time, for a table of many weeks."""
    from src.data.repository import query_dataframe
    todo: dict = {}                                                       # (symbol, expiry) -> its days
    for d, w in want.items():
        d = ob._as_date(d)
        for s, es in w.items():
            for e in es:
                if e is not None and pd.notna(e) and ob._as_date(e) > d:
                    todo.setdefault((s, ob._as_date(e)), set()).add(d)
    if not todo:
        return {}
    days = sorted({d for x in todo.values() for d in x})
    syms, exps = sorted({s for s, _ in todo}), sorted({e for _, e in todo})
    start = {d: (ob._day(d) - pd.Timedelta(days=ob.LOOKBACK_DAYS)).date() for d in days}
    cal = query_dataframe("""SELECT DISTINCT trade_date FROM index_data
                             WHERE index_name = 'Nifty 50' AND trade_date BETWEEN ? AND ?""", [start[days[0]], days[-1]])
    sessions = sorted(pd.to_datetime(cal["trade_date"])) if not cal.empty else []
    lo = {}
    for d in days:
        x = [y for y in sessions if ob._day(start[d]) <= y <= ob._day(d)]
        lo[d] = x[-POS_WIN].date() if len(x) >= POS_WIN else start[d]
    first = min(lo.values())
    moved = ob.adjustment_dates(start[days[0]], days[-1])
    sm, em = ", ".join("?" * len(syms)), ", ".join("?" * len(exps))
    raw = query_dataframe(
        f"""SELECT symbol, expiry_date, trade_date, strike_price, option_type, close_price, high_price,
                   low_price, contracts, value_lacs, open_interest, chg_in_oi
            FROM fno_bhavcopy WHERE instrument = ? AND trade_date BETWEEN ? AND ?
              AND symbol IN ({sm}) AND expiry_date IN ({em})""", [inst, first, days[-1], *syms, *exps])
    if raw.empty:
        return {}
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    raw["expiry_date"] = pd.to_datetime(raw["expiry_date"]).dt.date
    fut = query_dataframe(
        f"""SELECT symbol, trade_date, expiry_date, close_price, open_interest, chg_in_oi, contracts, value_lacs
            FROM fno_bhavcopy WHERE instrument = ? AND trade_date BETWEEN ? AND ? AND symbol IN ({sm})""",
        ["FUTIDX" if inst == "OPTIDX" else "FUTSTK", first, days[-1], *syms])
    fut["trade_date"], fut["expiry_date"] = pd.to_datetime(fut["trade_date"]), pd.to_datetime(fut["expiry_date"]).dt.date
    px = {}
    if inst == "OPTSTK":
        q = query_dataframe(
            f"""SELECT symbol, trade_date, close_price c FROM daily_data
                WHERE trade_date IN ({", ".join("?" * len(days))}) AND symbol IN ({sm})
                ORDER BY symbol, trade_date, CASE series WHEN 'EQ' THEN 0 ELSE 1 END""", [*days, *syms])
        q = q.drop_duplicates(["symbol", "trade_date"], keep="first")
        px = {(s, ob._as_date(t)): float(c) for s, t, c in zip(q["symbol"], q["trade_date"], q["c"]) if pd.notna(c) and c > 0}
    raw = raw.sort_values("trade_date", kind="stable").reset_index(drop=True)
    fut = fut.sort_values("trade_date", kind="stable").reset_index(drop=True)
    by, fby = raw.groupby(["symbol", "expiry_date"]).indices, fut.groupby("symbol").indices
    chain, rday, fday = _all_chains(raw, by, sessions), raw["trade_date"].to_numpy(), fut["trade_date"].to_numpy()
    out: dict = {}
    for (s, e), ds in sorted(todo.items()):
        c, r = chain.get((s, e)), by.get((s, e))
        if c is None:
            continue
        f = fby.get(s, np.array([], dtype=int))
        for d in sorted(ds):
            a = max((x for x in moved.get(s, ()) if start[d] < x <= d), default=None)
            low, t = np.datetime64(max(lo[d], a) if a else lo[d]), np.datetime64(d)
            cut = lambda y: slice(np.searchsorted(y, low), np.searchsorted(y, t, "right"))   # noqa: B023, E731
            k = cut(c["day"])
            rows = lambda: (raw.iloc[r[cut(rday[r])]], fut.iloc[f[cut(fday[f])]])            # noqa: B023, E731
            got = _positions_on(s, e, d, rows, {n: v[k] for n, v in c.items()}, px.get((s, d), np.nan), bool(a),
                                inst == "OPTIDX", counts)
            if got:
                out.setdefault(d, {})[(s, e)] = got
    return out


_APART = 1e7           # above any strike: one contract's strikes never meet another's


def _all_chains(raw: pd.DataFrame, by: dict, sessions: list) -> dict:
    """{(symbol, expiry): its rows with their states, oldest first, as arrays}. ob.prepare_chain run ONCE for all of them:
    each contract's strikes are moved to a range of their own, and back. In shares: a lot only divides, and every
    side and share here is a ratio."""
    num = np.empty(len(raw), dtype="int64")
    for n, k in enumerate(by.values()):
        num[k] = n
    strike = pd.to_numeric(raw["strike_price"], errors="coerce").astype("float64")
    c = ob.apply_states(ob.prepare_chain(raw.assign(strike_price=strike + num * _APART), 1, sessions))
    c = c.sort_values("trade_date", kind="stable")
    K = c["K"].to_numpy(float)
    n = np.floor(K / _APART).astype("int64")
    x = {"day": c["trade_date"].to_numpy(), "K": np.round(K - n * _APART, 4), "call": (c["side"] == "CE").to_numpy(),
         "oi": c["oi"].to_numpy(float), "px": c["px"].to_numpy(float), "lean": c["lean"].to_numpy(),
         "chg": c["d_oi"].abs().fillna(0.0).to_numpy(float)}
    at = pd.Series(n).groupby(n).indices
    return {key: {a: v[at[i]] for a, v in x.items()} for i, key in enumerate(by) if i in at}


def _level(c: dict, px: float) -> tuple:
    """(the options' own forward, its straddle) of one session: ob.forward_level and ob._straddle in plain arrays."""
    ok = np.isfinite(c["px"])
    a, b = ok & c["call"], ok & ~c["call"]
    ks, i, j = np.intersect1d(c["K"][a], c["K"][b], return_indices=True)
    if not len(ks):
        return np.nan, np.nan
    ce, pe = c["px"][a][i], c["px"][b][j]
    near = np.argsort(np.abs(ks - px) if px and np.isfinite(px) else np.abs(ce - pe), kind="stable")[:7]
    F = float(np.median(ks[near] + ce[near] - pe[near]))
    m = int(np.abs(ks - F).argmin())                               # the lower strike on a tie, as _straddle
    tot = float(ce[m] + pe[m])
    return F, np.nan if abs(ks[m] - F) > max(0.02 * F, 0.5 * tot) else tot


_LOT_VALUE = 1e7       # rupees: no lot was ever worth near one crore (NSE keeps them at some 5 to 20 lakh)


def _positions_on(sym: str, exp: date, d: date, rows, c: dict, px: float, cut: bool, index: bool, counts: bool) -> dict:
    """One contract on one day: `c` (its states, in shares) = the window up to that day, oldest first; `rows()` = the
    window's raw option and future rows, for the lot. `cut` = the window starts at a change of units, so its first
    session has nothing to compare with."""
    t = np.datetime64(d)
    now = c["day"] == t
    if not now.any() or not (c["oi"][now].sum() > 0):
        return {}
    left = ob.sessions_left(d, exp)
    F, straddle = _level({k: v[now] for k, v in c.items()}, px)
    spot = px
    if not np.isfinite(px) or (np.isfinite(F) and abs(px / F - 1) > ob.SPOT_FUT_TOL and left <= 60):
        spot = F                                                # as session_summary: no price, or another series' price
    K, oi = c["K"][now], c["oi"][now]
    ks = np.unique(K[oi > 0]).tolist()
    step = ob.listed_step(K, spot, index)
    g = ob.auto_gap(ob.gap_choices(step, sym), step, spot, straddle, sym)
    lad = ob.ladder_strikes(ks, float(spot) if np.isfinite(spot) else float(np.median(ks)) if ks else 0.0, g)
    on = np.isin(c["K"], lad)
    days = np.unique(c["day"][on])[-FLOW_N:]                    # _flow's arithmetic from here
    if not len(days):
        return {}
    use = on & (c["day"] >= days[0])
    if cut:                                                     # a new unit: the first session's change is unknown
        use &= c["day"] > c["day"][0]
    b5, r5 = float(c["chg"][use & (c["lean"] > 0)].sum()), float(c["chg"][use & (c["lean"] < 0)].sum())
    held = float(c["oi"][on & now].sum())
    active = (b5 + r5) / len(days) / held if held > 0 else np.nan
    f5 = (b5 - r5) / (b5 + r5) if b5 + r5 > 0 else np.nan
    out = dict(flow5=f5, active=active, n_flow=len(days), left=left)
    if not counts and np.isfinite(spot) and (b5 + r5) * spot >= FLOW_LOTS * _LOT_VALUE:
        return dict(stance=stance_of(f5, active), **out)        # over FLOW_LOTS contracts whatever the lot is
    raw, fut = rows()
    same = fut[(fut["expiry_date"] == exp).to_numpy(dtype=bool)]
    lot = float(ob.contract_lot(raw, same) or ob._front_lot(fut, d) or ob.infer_lot(raw[raw["trade_date"].to_numpy() == t]) or 1)
    b5, r5 = b5 / lot, r5 / lot
    return dict(stance=stance_of(f5, active, b5 + r5), **out) | (dict(bull5=b5, bear5=r5) if counts else {})
