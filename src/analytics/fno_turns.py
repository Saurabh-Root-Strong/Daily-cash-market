"""
F&O Trades: the stocks whose near AND next month futures stance just turned.

The stance is Futures Analysis' trend rule (src/analytics/futures_stance.py), read per month on the
same panel, so every label here is the label that page shows. This module only finds the CHANGES.

What counts as a turn
    joint label = the near and the next month's stance when the two AGREE (LONG / SHORT / FLAT);
                  'mixed' when they disagree (one month has turned, the other not yet)
    a stock is on a list when its joint label today differs from its joint label `window` sessions
    back (its own sessions): LONG list = now LONG, was not; SHORT list = now SHORT, was not; went FLAT
    = now FLAT, was LONG or SHORT. A direct LONG -> SHORT in one session is rare (about 1 stock a
    day): most turns pass through FLAT, so a one-session window misses them. The window sees through.

Measured before building (scripts/study_fno_turns.py, 2023-01..2026-12, F&O stocks, 28,701 turns
over a 5-session window): a turn does NOT call the stock against the others. Next 1/2/5/10/21
sessions, net of the same day's average stock move, counted per market DAY: no cell of ~50 reached
|t| 2.5, hit rates 46-54%, and the halves disagree (SHORT -> LONG: +22bp over 5 sessions in 2023-24,
-25bp in 2025-26). Options agreeing with the turn (the whole book's 5-session word, 40 stocks) did not
help either (agree t +0.9 at 5 sessions; it agreed 70% of the time - it restates the price). So the
lists are WHAT CHANGED, never what to trade; the page quotes, per kind of turn, how often the new
label lasted and how often the stock then beat the others, from outcomes known by the board's date.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.analytics import options_board as ob
from src.analytics import futures_stance as fs

WINDOWS = (1, 3, 5, 10)
HOLD_K = 5                    # sessions ahead the 'lasted' and 'beat the others' odds are counted over
MIN_CASES = 30
SIDES = ("long", "short", "flat")


def _gap_days(k: int) -> float:
    """k sessions spanning more calendar days than this crossed a stretch out of F&O."""
    return k * 1.6 + 6


# ── measured (scripts/study_fno_turns.py, 17 Dec 2026, panel through 16 Dec 2026) ────────────
# Per kind of turn over a 5-session window: (turns, net move over the next 5 sessions in bp signed by
# the new side, t per market day, share of turns whose stock beat the others in 5 sessions).
STUDY = {
    "span": "Jan 2023 – Dec 2026", "turns": 28701, "window": 5, "best_t": 2.2, "cells": 50,
    "kinds": {"short→long": (2852, -1.1, -0.10, 0.469), "flat→long": (2514, 7.1, 0.73, 0.481),
              "long→short": (2713, 14.4, 1.37, 0.536), "flat→short": (2607, 13.2, 1.38, 0.522),
              "long→flat": (5404, None, None, None), "short→flat": (5632, None, None, None)},
    "halves": {"short→long": (22.5, -24.8), "long→short": (6.6, 22.3)},     # 5-session bp, 2023-24 / 2025-26
    "options_agree_t": 0.93, "options_agree_share": 0.70, "median_run": {"long": 3, "short": 4, "flat": 2},
}


# ── the frame: one row per stock and session ─────────────────────────────────────────────────
def joint_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Every F&O stock's month labels per session, the joint label, its run, the chained all-months
    price (log) and the 5-session outcomes the odds are counted from.

    columns: symbol, trade_date, all, near, next, far, joint, prev_lab (the label of the run before),
             run_start, run_n (sessions the run has stood, today included), lp, turn (₹ Cr, all months),
             near_exp, near_left, x5 (next HOLD_K sessions' move minus the same day's average stock),
             j5 (joint label HOLD_K sessions on), o5 (that session's date)"""
    if panel is None or panel.empty:
        return pd.DataFrame()
    p = panel[(panel["inst"] == "FUTSTK") & panel["slot"].isin(["all", "near", "next", "far"])]
    p = p[["symbol", "slot", "trade_date", "stance", "ret1", "turn", "expiry", "left"]].copy()
    for c in ("symbol", "slot", "stance"):
        p[c] = p[c].astype(object)
    w = p.pivot_table(index=["symbol", "trade_date"], columns="slot", values="stance", aggfunc="first")
    w = w.reindex(columns=["all", "near", "next", "far"])
    a = p[p["slot"] == "all"].set_index(["symbol", "trade_date"])[["ret1", "turn"]]
    n = p[p["slot"] == "near"].set_index(["symbol", "trade_date"])[["expiry", "left"]]
    w = w.join(a).join(n.rename(columns={"expiry": "near_exp", "left": "near_left"})).reset_index()
    w.columns.name = None
    w = w.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    w["joint"] = np.where((w["near"] == w["next"]) & w["near"].isin(SIDES), w["near"], "mixed")
    w.loc[w["near"].isna() | w["next"].isna(), "joint"] = "no data"
    w.loc[(w["near"] == "no data") | (w["next"] == "no data"), "joint"] = "no data"
    g = w.groupby("symbol", sort=False)
    # a run restarts after a stretch out of F&O: the label before the gap is not 'the label before'
    gap = (w["trade_date"] - g["trade_date"].shift()).dt.days > _gap_days(1)
    w["_gap"] = gap
    new = (w["joint"] != g["joint"].shift()) | gap
    w["run"] = new.astype(int).groupby(w["symbol"]).cumsum()
    k = [w["symbol"], w["run"]]
    w["run_start"] = w.groupby(k)["trade_date"].transform("first")
    w["run_n"] = w.groupby(k).cumcount() + 1
    runs = w.groupby(["symbol", "run"], sort=False).agg(lab=("joint", "first"), after_gap=("_gap", "first"))
    runs["prev_lab"] = runs.groupby(level=0)["lab"].shift().where(~runs["after_gap"].astype(bool))
    w = w.merge(runs[["prev_lab"]], left_on=["symbol", "run"], right_index=True, how="left").drop(columns="_gap")
    r = np.log1p(w["ret1"].astype("float64").fillna(0.0))
    w["lp"] = r.groupby(w["symbol"]).cumsum()
    g = w.groupby("symbol", sort=False)
    fwd = g["lp"].shift(-HOLD_K) - w["lp"]
    w["o5"] = g["trade_date"].shift(-HOLD_K)
    ok = (w["o5"] - w["trade_date"]).dt.days <= _gap_days(HOLD_K)
    w["f5"] = np.expm1(fwd.where(ok))
    w["x5"] = w["f5"] - w.groupby("trade_date")["f5"].transform("mean")
    w["j5"] = g["joint"].shift(-HOLD_K).where(ok)
    return w.drop(columns=["run"])


def _was(jf: pd.DataFrame, day, window: int) -> pd.DataFrame:
    """Per stock with a row on `day`: its joint label `window` of its own sessions back (NaN when those
    sessions cross a stretch out of F&O)."""
    d = jf[jf["trade_date"] <= pd.Timestamp(day)]
    t = d.groupby("symbol", sort=False).tail(window + 1)
    first = t.groupby("symbol", sort=False).head(1).set_index("symbol")
    cnt = t.groupby("symbol", sort=False).size()
    out = pd.DataFrame({"was": first["joint"], "was_date": first["trade_date"]})
    out.loc[cnt.reindex(out.index) < window + 1, "was"] = np.nan
    return out


def kind_of(was, now) -> Optional[str]:
    if pd.isna(was) or was in ("no data",) or now in ("no data", "mixed") or was == now:
        return None
    if now == "flat" and was not in ("long", "short"):
        return None
    return f"{was}→{now}"


def turns(jf: pd.DataFrame, day, window: int) -> pd.DataFrame:
    """Every stock whose joint label on `day` differs from `window` sessions back, one row each:
    symbol, now, was, kind, list ('long' / 'short' / 'flat'), reversal (was the opposite side),
    via (the label in between when it differs from `was`), turned_on, held, since (all-months price
    move from the close of the turn session), since_sig (signed by the new side), far, all, turn_cr
    (median ₹ Cr/day, last 21 sessions), near_exp, near_left."""
    day = pd.Timestamp(ob._day(day))
    today = jf[jf["trade_date"] == day].set_index("symbol")
    if today.empty:
        return pd.DataFrame()
    was = _was(jf, day, window)
    t = today.join(was, how="left")
    t["was_date"] = pd.to_datetime(t["was_date"])
    stale = (day - t["was_date"]).dt.days > _gap_days(window)
    t.loc[stale, "was"] = np.nan
    t["kind"] = [kind_of(w, n) for w, n in zip(t["was"], t["joint"])]
    t = t[t["kind"].notna()].copy()
    if t.empty:
        return pd.DataFrame()
    t["list"] = t["joint"]
    t["reversal"] = ((t["was"] == "long") & (t["joint"] == "short")) | ((t["was"] == "short") & (t["joint"] == "long"))
    t["via"] = np.where(t["prev_lab"].notna() & (t["prev_lab"] != t["was"]), t["prev_lab"], None)
    # price from the close of the session the label appeared (the first close it could be acted on)
    d = jf[(jf["symbol"].isin(t.index)) & (jf["trade_date"] <= day)]
    lp0 = d.set_index(["symbol", "trade_date"])["lp"]
    start_lp = np.array([lp0.get((s, r), np.nan) for s, r in zip(t.index, t["run_start"])])
    t["since"] = np.expm1(t["lp"].to_numpy() - start_lp)
    sign = t["joint"].map({"long": 1.0, "short": -1.0})
    t["since_sig"] = t["since"] * sign
    tv = d.groupby("symbol")["turn"].apply(lambda s: float(s.tail(fs.MOM_N).median()))
    t["turn_cr"] = tv.reindex(t.index)
    t = t.rename(columns={"joint": "now", "run_start": "turned_on", "run_n": "held"})
    t["order"] = np.where(t["reversal"], 0, 1)
    t = t.sort_values(["order", "turned_on", "turn_cr"], ascending=[True, False, False])
    keep = ["now", "was", "kind", "list", "reversal", "via", "turned_on", "held", "since", "since_sig", "far", "all",
            "near", "next", "turn_cr", "near_exp", "near_left", "was_date"]
    return t[keep].reset_index()


def pressures(panel: pd.DataFrame, day, model, symbols) -> pd.DataFrame:
    """Near and next month's pressure (chance the label is the same 10 sessions on) for `symbols`
    on `day`, the same arithmetic as fs.board."""
    day = pd.Timestamp(ob._day(day))
    if model is None or not len(symbols):
        return pd.DataFrame(columns=["symbol", "p_near", "p_next"])
    p = panel[panel["symbol"].isin(list(symbols)) & panel["slot"].isin(["near", "next"]) & (panel["trade_date"] <= day)]
    p = p.sort_values("trade_date").groupby(["symbol", "slot"], observed=True).tail(fs.PRESS_H + 1).copy()
    for c in ("symbol", "slot", "stance"):
        p[c] = p[c].astype(object)
    f = fs.pressure_frame(p)
    f = f[f["trade_date"] == day]
    X = np.column_stack([np.ones(len(f)), f[["lhead", "slope", "oi_back"]].to_numpy(dtype="float64")])
    pr = 1.0 / (1.0 + np.exp(-np.clip(X @ model, -30, 30)))
    f = f.assign(pr=np.where(f["stance"].isin(["long", "short"]) & np.isfinite(pr), pr, np.nan))
    out = f.pivot_table(index="symbol", columns="slot", values="pr", aggfunc="first")
    out = out.reindex(columns=["near", "next"]).rename(columns={"near": "p_near", "next": "p_next"})
    return out.reset_index()


def events(jf: pd.DataFrame, window: int) -> pd.DataFrame:
    """Every past turn on the session it happened: the first session of a new joint label whose label
    `window` sessions back was different. One row per turn, with its 5-session outcome."""
    g = jf.groupby("symbol", sort=False)
    was = g["joint"].shift(window)
    span = (jf["trade_date"] - g["trade_date"].shift(window)).dt.days
    was = was.where(span <= _gap_days(window))
    first = jf["run_n"] == 1
    kind = pd.Series([kind_of(w, n) if f else None for w, n, f in zip(was, jf["joint"], first)], index=jf.index)
    e = jf.loc[kind.notna(), ["symbol", "trade_date", "joint", "x5", "j5", "o5", "f5"]].copy()
    e["kind"] = kind[kind.notna()]
    e["was"] = was[kind.notna()]
    return e.reset_index(drop=True)


def kind_odds(ev: pd.DataFrame, day) -> pd.DataFrame:
    """Per kind of turn, from turns whose 5-session outcome was known by `day`:
    n, lasted (share still the same joint label HOLD_K sessions on), beat (share whose stock beat the
    day's other stocks over those sessions, the move signed by the new side; FLAT turns: NaN)."""
    day = pd.Timestamp(ob._day(day))
    e = ev[(ev["o5"] <= day) & ev["j5"].notna()]
    if e.empty:
        return pd.DataFrame(columns=["kind", "n", "lasted", "beat"])
    sign = e["joint"].map({"long": 1.0, "short": -1.0})
    e = e.assign(lasted=(e["j5"] == e["joint"]).astype(float), beat=np.where(sign.notna(), (e["x5"] * sign > 0), np.nan))
    e.loc[e["x5"].isna(), "beat"] = np.nan
    return e.groupby("kind").agg(n=("lasted", "size"), lasted=("lasted", "mean"), beat=("beat", "mean")).reset_index()


# ── one stock's record ───────────────────────────────────────────────────────────────────────
def strip(jf: pd.DataFrame, symbol: str, day, n: int = 25) -> pd.DataFrame:
    """The last `n` sessions of the stock's labels: rows = joint, all, near, next; columns = dates,
    newest first."""
    d = jf[(jf["symbol"] == symbol) & (jf["trade_date"] <= pd.Timestamp(ob._day(day)))].tail(n)
    return d.set_index("trade_date")[["joint", "all", "near", "next"]].T.iloc[:, ::-1]   # newest first


def stock_turns(jf: pd.DataFrame, ev: pd.DataFrame, symbol: str, day, last: int = 20) -> pd.DataFrame:
    """The stock's past turns (into LONG / SHORT / FLAT) up to `day`, newest first, each with how long
    the new label lasted, the price over it (signed by the side), and the next 5 sessions against the
    other stocks (only when known by `day`)."""
    day = pd.Timestamp(ob._day(day))
    e = ev[(ev["symbol"] == symbol) & (ev["trade_date"] <= day)].tail(last).copy()
    if e.empty:
        return e
    s = jf[(jf["symbol"] == symbol) & (jf["trade_date"] <= day)].reset_index(drop=True)
    pos = {d: i for i, d in enumerate(s["trade_date"])}
    lab = s["joint"].to_numpy()
    lp = s["lp"].to_numpy()
    out = []
    for r in e.itertuples():
        i = pos[r.trade_date]
        j = i
        while j + 1 < len(s) and lab[j + 1] == lab[i]:
            j += 1
        ongoing = j == len(s) - 1
        sign = {"long": 1.0, "short": -1.0}.get(r.joint, np.nan)
        # to the close of the session the label changed (the first close a holder of the label could act
        # on), the Futures Analysis backtest's convention; an ongoing run to the latest close
        k = j if ongoing else j + 1
        move = float(np.expm1(lp[k] - lp[i]))
        known = pd.notna(r.o5) and r.o5 <= day
        out.append({"trade_date": r.trade_date, "kind": r.kind, "was": r.was, "now": r.joint,
                    "lasted": j - i + 1, "ongoing": ongoing, "until": s["trade_date"].iloc[j],
                    "next_lab": None if ongoing else lab[j + 1],
                    "move": move, "move_sig": move * sign if np.isfinite(sign) else np.nan,
                    "x5": float(r.x5) * sign if known and np.isfinite(sign) and pd.notna(r.x5) else np.nan,
                    "x5_known": known})
    return pd.DataFrame(out).iloc[::-1].reset_index(drop=True)


def daily_counts(jf: pd.DataFrame, window: int) -> pd.DataFrame:
    """Per session: how many stocks sat on each list (turned LONG / SHORT / went FLAT within `window`)
    and how many stocks had a reading. A day when far more stocks than usual turn the same way is the
    MARKET turning, not the stocks: the page compares the day with the usual count."""
    g = jf.groupby("symbol", sort=False)
    was = g["joint"].shift(window)
    span = (jf["trade_date"] - g["trade_date"].shift(window)).dt.days
    was = was.where(span <= _gap_days(window))
    now = jf["joint"]
    ok = was.notna() & ~was.isin(["no data"]) & (was != now)
    lst = pd.Series(np.select([ok & (now == "long"), ok & (now == "short"),
                               ok & (now == "flat") & was.isin(["long", "short"])], ["long", "short", "flat"], ""),
                    index=jf.index)
    out = pd.crosstab(jf["trade_date"], lst).reindex(columns=["long", "short", "flat"], fill_value=0)
    out["stocks"] = jf.groupby("trade_date")["symbol"].size()
    return out


# ── early signs of a turn (scripts/study_fno_turns_early.py, 17 Dec 2026, Jan 2023 – Dec 2026, 195,767
# stock-days). The LABEL turning can be seen coming: walk-forward AUC 0.769 / 0.771 / 0.769 in 2024 / 25 / 26
# (mostly the near month's z sitting within 0.25σ of the line: 70% leave within 5 sessions vs 29%). The
# PRICE turning cannot: AUC 0.500 / 0.494 / 0.503. The label is a 21-session z-score, so it turns when old
# returns drop out of its window: arithmetic, not news. None of 8 signs (z near the line, z falling, far
# month against, all months already off, 5-day futures word against, near OI against, turnover spike,
# volatility expanding) passed |t| 3 with both halves; the closest, OI against the trend (-22bp over 5
# sessions, t -1.9) splits -3.2 / +0.4 by half. Trend -> FLAT or near≠next today: the price did not follow
# (halves +17 / -8bp). Trading the joint label on the full daily series, market-netted, 0.10% a change:
# gross +1.5%/yr (t 1.1), net -3.1%/yr (t -2.3); flat on a warning -3.5%, reverse on a warning -4.9%,
# 2-session confirmation -1.8%. 30% of new LONG / SHORT runs last one session; 12% of changes snap back
# the next session.
EARLY = {"auc_label": (0.769, 0.771, 0.769), "auc_price": (0.500, 0.494, 0.503), "signs": 8,
         "head_small": (0.70, 0.29), "oi_against": (-22, -1.9, (-3.2, 0.4)),
         "trade": {"hold": (1.5, -3.1), "flat_on_warning": -3.5, "reverse_on_warning": -4.9, "confirm2": -1.8},
         "one_session_runs": 0.30, "snap_back": 0.12, "stock_days": 195767}
