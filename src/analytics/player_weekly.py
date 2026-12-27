"""
Week by week: is a player's main position still being built, or being taken apart?

Big positions are opened and closed over weeks, so one session says little. For each player:

    futures  = net index futures (longs - shorts), contracts in the lot size of the last day
    options  = bullish minus bearish side, % of all open index-option contracts, 5-session sums
               (raw option contracts are mostly weekly settlement: see player_stance.py)

read at the last session of each calendar week. The "main trend" runs from a start to a peak. It begins as the
largest swing of the last WINDOW weeks and then HOLDS (`anchored_frame`):

    new extreme        the peak moves up to it
    all given back     the side changes; the old peak becomes the start
    peak too old       more than WINDOW weeks ago: read afresh from the last WINDOW weeks

Until 27 Dec 2026 the swing was re-read from a sliding window every week (`trend_frame`, still used by
index_weekly.py). About half of its side changes came only from an old high or low sliding out of the window,
with the player doing nothing.

    given back = how much of start -> peak has been undone since the peak
    under WEAK            still building
    WEAK to TURN          weakening
    TURN and above        turning
    a swing under half the usual size of the past two years = no clear trend

Only weeks up to as_of are used; nothing here waits for a later week. A stage describes the position, it does
not call Nifty (scripts/study_player_weekly.py).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.analytics.big_players import OPT_LOT_STEPS, PLAYER_ORDER, _flow_state, _load, _lot_adjust, lot_change
from src.analytics.player_legs import LEGS, main_reason, moved
from src.analytics.player_stance import DEAD, OPT_EXPIRY_DROP, Z_MIN, Z_WIN, build, fut_settled

WINDOW = 13                 # weeks: one quarter
SHOW_WEEKS = 18             # rows in the weekly table: four months (user, 27 Dec 2026)
WEAK, TURN = 0.15, 0.50
SIZE_WIN, SIZE_MIN = 104, 26
QUIET = 0.5                 # of the usual swing size
WK_WIN, WK_MIN = 52, 26     # a week's change is judged against the past year of weekly changes
# scripts/study_player_weekly.py, 27 Dec 2026. How often a stage goes on to undo the whole move is counted live, on
# weeks up to the day read (`odds`); CHANCE is the same count on the players' own weekly changes in shuffled order.
# WEAKENING is above it in all six books (42-50 against 31-33, p 0.01-0.08; the players mirror each other, so not six
# separate proofs). TURNING is not clearly above it (56-69 against 58-62).
CHANCE = {"weakening": 33, "turning": 61}
ODDS_PLAYERS, ODDS_MIN = ("FII", "Pro", "Client"), 20
HOW = {"LB": ("up", "new longs"), "SC": ("up", "shorts closing"),
       "SB": ("down", "new shorts"), "LU": ("down", "longs closing")}


def week_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each Monday-Sunday week (a holiday week simply has fewer sessions)."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W")).last().to_numpy())


def trend_frame(v: pd.Series) -> pd.DataFrame:
    """One row per week from the weekly level v: side, stage, start, peak and share given back."""
    x = v.to_numpy(dtype=float)
    n = len(x)
    out = pd.DataFrame({"side": 0, "back": np.nan, "size": np.nan, "start_i": -1, "peak_i": -1}, index=v.index)
    side, back, size, si, pi = (out[c].to_numpy().copy() for c in out)
    for i in range(WINDOW, n):
        w = x[i - WINDOW:i + 1]
        if not np.isfinite(w).all():
            continue
        hi, lo = WINDOW - int(np.argmax(w[::-1])), WINDOW - int(np.argmin(w[::-1]))   # latest of equals
        if w[hi] == w[lo]:
            continue
        a, b = min(hi, lo), max(hi, lo)
        side[i] = 1 if b == hi else -1
        size[i] = abs(w[b] - w[a])
        back[i] = abs(w[b] - w[-1]) / size[i]
        si[i], pi[i] = i - WINDOW + a, i - WINDOW + b
    out["side"], out["back"], out["size"], out["start_i"], out["peak_i"] = side, back, size, si, pi
    usual = out["size"].rolling(SIZE_WIN, min_periods=SIZE_MIN).median()
    out["stage"] = np.select(
        [out["side"].eq(0) | usual.isna(), out["size"] < QUIET * usual, out["back"] < WEAK, out["back"] < TURN],
        ["no data", "none", "building", "weakening"], "turning")
    return out


def anchored_frame(v: pd.Series) -> pd.DataFrame:
    """trend_frame's columns, but a trend holds until it is undone, beaten, or its peak is over WINDOW weeks old."""
    x = v.to_numpy(dtype=float)
    out = pd.DataFrame({"side": 0, "back": np.nan, "size": 0.0, "start_i": -1, "peak_i": -1}, index=v.index)
    side, back, size, si, pi = (out[c].to_numpy().copy() for c in out)

    def last(w, k):                                         # latest of equals
        return len(w) - 1 - int(k(w[::-1]))
    s = p = None
    for i in range(WINDOW, len(x)):
        w, o = x[i - WINDOW:i + 1], i - WINDOW
        d = 0 if s is None else 1 if x[p] > x[s] else -1
        if d and d * (x[i] - x[p]) >= 0:
            p, s = i, o + last(d * w, np.argmin)
        elif d and d * (x[i] - x[s]) <= 0:
            s, p = p, i
        elif not d or i - p > WINDOW:
            s, p = sorted((o + last(w, np.argmax), o + last(w, np.argmin)))
        if x[s] == x[p]:                                    # nothing moved at all
            s = p = None
            continue
        side[i], size[i] = (1 if x[p] > x[s] else -1), abs(x[p] - x[s])
        back[i], si[i], pi[i] = abs(x[p] - x[i]) / size[i], s, p
    out["side"], out["back"], out["size"], out["start_i"], out["peak_i"] = side, back, size, si, pi
    usual = out["size"].where(out["side"] != 0).rolling(SIZE_WIN, min_periods=SIZE_MIN).median()
    out["stage"] = np.select(
        [usual.isna(), out["size"] < QUIET * usual, out["back"] < WEAK, out["back"] < TURN],
        ["no data", "none", "building", "weakening"], "turning")
    return out


def events(t: pd.DataFrame, stage: str) -> list[int]:
    """The first week each separate move (one per peak) showed the stage."""
    seen, out = set(), []
    for i in np.where(t["stage"] == stage)[0]:
        k = int(t["peak_i"].iloc[i])
        if k not in seen:
            seen.add(k)
            out.append(int(i))
    return out


def completes(v: np.ndarray, t: pd.DataFrame, i: int) -> int | None:
    """1 = the whole move of week i was undone before a new extreme, 0 = the new extreme came first, None = open."""
    a, b = v[int(t["start_i"].iloc[i])], v[int(t["peak_i"].iloc[i])]
    for x in v[i + 1:]:
        done = (b - x) / (b - a)
        if done >= 1:
            return 1
        if done <= 0:
            return 0
    return None


def odds(v: np.ndarray, t: pd.DataFrame, stage: str) -> tuple[int, float] | None:
    """(finished cases, % that went all the way) among the weeks in t; None under ODDS_MIN cases."""
    got = [g for g in (completes(v, t, i) for i in events(t, stage)) if g is not None]
    return (len(got), 100 * float(np.mean(got))) if len(got) >= ODDS_MIN else None


def _levels(wide: dict, fr: dict, p: str) -> dict:
    w = wide[p]
    net = (_lot_adjust(w["fut_idx_long"]) - _lot_adjust(w["fut_idx_short"])).where(fr[p, "fut"]["ok"])
    return {"fut": net, "opt": fr[p, "opt"]["share"]}


def _week_open(last: pd.Timestamp) -> bool:
    """True when a session is still to come in last's week. Held sessions decide where they are known: the
    holiday file misses 22 holidays of 2021-24. The calendar is public beforehand, so this is not look-ahead."""
    from src.analytics.options_board import _holidays, _session_days
    d = last.date()
    later = [x for x in _session_days() if x > d]
    if later:
        return min(later) <= d + timedelta(days=6 - d.weekday())
    off = _holidays()
    return any((d + timedelta(days=k)) not in off for k in range(1, 5 - d.weekday()))


def _side(chg: pd.Series, win: int = WK_WIN, least: int = WK_MIN) -> pd.Series:
    """up / down / flat for each change, against the usual change of the past year."""
    z = chg / np.sqrt((chg ** 2).rolling(win, min_periods=least).mean())
    return pd.Series(np.select([z.isna(), z > DEAD, z < -DEAD], ["no data", "up", "down"], "flat"), index=chg.index)


def weekly_rows(wide: dict, fr: dict, px: pd.DataFrame, exp: pd.DatetimeIndex, p: str, n: int = SHOW_WEEKS) -> list[dict]:
    """The last n weeks, newest first. A week is read at its last session with a complete futures file.

    fut = "expiry" (no side): the week's side came only from contracts expiring; on its trading days the player went
    the other way (45% of Pro's expiry weeks with a side since 2018, 26% of FII's)."""
    w, ok = wide[p], fr[p, "fut"]["ok"]
    ends = week_ends(ok.index[ok])
    if len(ends) < 2:
        return []
    L, S = (_lot_adjust(w[c]).reindex(ends) for c in ("fut_idx_long", "fut_idx_short"))
    net = L - S
    settled = fut_settled(wide, ok, exp)
    daily = (_lot_adjust(w["fut_idx_long"]) - _lot_adjust(w["fut_idx_short"])).where(ok).dropna().diff()
    traded = daily.mask(settled.reindex(daily.index), 0.0).cumsum().reindex(ends).diff()
    opt = fr[p, "opt"]["share"].reindex(ends)
    fut_side, opt_side = _side(net.diff()), _side(opt.diff())
    nifty = 100 * px["close_val"].reindex(ends).pct_change(fill_method=None)
    count = pd.Series(1, index=fr[p, "fut"].index).groupby(fr[p, "fut"].index.to_period("W")).sum()
    out = []
    for i in range(len(ends) - 1, max(len(ends) - 1 - n, 0), -1):
        a, b = ends[i - 1], ends[i]
        expiry = bool(settled[(settled.index > a) & (settled.index <= b)].any())
        side, how = fut_side.iloc[i], None
        if expiry and side in ("up", "down") and not traded.iloc[i] * (net.iloc[i] - net.iloc[i - 1]) > 0:
            side = "expiry"
        if not expiry and side in ("up", "down"):
            s, word = HOW.get(_flow_state(L.iloc[i] - L.iloc[i - 1], S.iloc[i] - S.iloc[i - 1]), (None, None))
            how = word if s == side else None
        out.append({"open": i == len(ends) - 1 and _week_open(b), "prev": a.date(), "end": b.date(), "sessions": int(count.iloc[i]), "expiry": expiry,
                    "gap": (b - a).days > 11, "lot": lot_change(a, b),
                    "long_chg": _v(L.iloc[i] - L.iloc[i - 1]), "short_chg": _v(S.iloc[i] - S.iloc[i - 1]),
                    "net_chg": _v(net.iloc[i] - net.iloc[i - 1]), "net": _v(net.iloc[i]),
                    "fut": side, "how": how, "opt": opt_side.iloc[i], "nifty": _v(nifty.iloc[i])})
    return out


def day_rows(wide: dict, fr: dict, px: pd.DataFrame, exp: pd.DatetimeIndex, p: str, weeks: list[dict]) -> dict:
    """{week end: the week's sessions, oldest first}. The futures changes of a week add up to its weekly row.

    Options are the contracts really added or cut that day (bullish minus bearish legs), against the player's usual
    day. Not the change of its share, as in the weekly row: after each weekly expiry the whole market's book refills,
    which shrinks a big bearish share by arithmetic. FII read BULLISH on 67% of days and BEARISH on 15% (2025-26);
    in contracts it is 41 / 39. 23 Dec 2026: +2,361 contracts, nothing, read BULLISH. On an expiry day (once a week)
    the settled contracts leave the book, so no side is given (`opt` = expiry)."""
    ok = fr[p, "fut"]["ok"]
    good = ok.index[ok]
    L, S = (_lot_adjust(wide[p][c]).reindex(good) for c in ("fut_idx_long", "fut_idx_short"))
    net = L - S
    dl, ds, dn = L.diff(), S.diff(), net.diff()
    monthly = fut_settled(wide, ok, exp).reindex(good)
    fut = _side(dn.mask(monthly), Z_WIN, Z_MIN)                 # an expiry day must not stretch the usual size
    o_ok = fr[p, "opt"]["ok"]
    legs = pd.DataFrame({c: _lot_adjust(wide[p][c], OPT_LOT_STEPS).where(o_ok) for c in LEGS["opt"]})
    size = sum(_lot_adjust(wide[q][c], OPT_LOT_STEPS) for q in PLAYER_ORDER
               for c in ("opt_idx_call_long", "opt_idx_put_long")).where(o_ok).rolling(21, min_periods=5).mean()
    book = sum(wide[q][["opt_idx_call_long", "opt_idx_put_long"]].sum(axis=1, min_count=2) for q in PLAYER_ORDER)
    settled = 100 * book.pct_change(fill_method=None) <= OPT_EXPIRY_DROP
    d_opt = sum(sign * legs[c] for c, (sign, _, _) in LEGS["opt"].items()).diff()
    opt = _side((d_opt / size).mask(settled), Z_WIN, Z_MIN)
    nifty = 100 * px["close_val"].pct_change(fill_method=None)
    pos = {d: i for i, d in enumerate(px.index)}
    out = {}
    for k in weeks:
        mon = k["end"] - timedelta(days=k["end"].weekday())
        rows = []
        for d in px.index[(px.index >= pd.Timestamp(mon)) & (px.index <= pd.Timestamp(mon + timedelta(days=6)))]:
            r = {"day": d.date(), "nifty": _v(nifty[d]), "file": bool(d in good)}
            if r["file"]:
                i = good.get_loc(d)
                a = good[i - 1] if i else None
                side, how = fut[d], None
                if monthly[d]:
                    side = "expiry"
                elif side in ("up", "down"):
                    s, word = HOW.get(_flow_state(dl[d], ds[d]), (None, None))
                    how = word if s == side else None
                o = "expiry" if settled.get(d, False) else opt.get(d, "no data")
                why = main_reason(moved(legs, "opt", legs.index[legs.index.get_loc(d) - 1], d), o) if o in ("up", "down") else None
                r |= {"long_chg": _v(dl[d]), "short_chg": _v(ds[d]), "net_chg": _v(dn[d]), "net": _v(net[d]),
                      "fut": side, "how": how, "opt": o, "why": why, "lot": lot_change(a, d) if a is not None else "",
                      "span": pos[d] - pos[a] if a is not None else 1}     # 2+ = the day before had no usable file
            rows.append(r)
        held = {r["day"] for r in rows}
        shut = [mon + timedelta(days=j) for j in range(5) if mon + timedelta(days=j) not in held]
        last = px.index[-1].date()
        from src.analytics.options_board import _holidays
        off = _holidays()
        out[k["end"]] = {"rows": rows, "closed": [x for x in shut if not k["open"] or x <= last or x in off],
                         "to_come": [x for x in shut if k["open"] and x > last and x not in off]}
    return out


def _v(x) -> float | None:
    return float(x) if np.isfinite(x) else None


def trend_now(level: pd.Series) -> dict:
    """The main trend at the last week of one book."""
    if not len(level) or not np.isfinite(level.iloc[-1]):
        return {"stage": "no data"}
    level = level.dropna()                  # one bad file must not blank the 13 weeks after it
    v = level.reindex(week_ends(level.index))
    t = anchored_frame(v)
    r = t.iloc[-1]
    if r["stage"] in ("no data", "none"):
        return {"stage": r["stage"]}
    s, k = int(r["start_i"]), int(r["peak_i"])
    run = 1
    key = list(zip(t["side"], t["stage"]))
    while run < len(key) and key[-1 - run] == key[-1]:
        run += 1
    return {"stage": r["stage"], "side": "up" if r["side"] > 0 else "down", "back": float(r["back"]),
            "start": v.index[s].date(), "start_v": float(v.iloc[s]), "peak": v.index[k].date(),
            "peak_v": float(v.iloc[k]), "now_v": float(v.iloc[-1]), "since_peak": len(v) - 1 - k, "weeks": run,
            "odds": odds(v.to_numpy(), t, r["stage"]) if r["stage"] in CHANCE else None}


def get_player_weekly(as_of: date, weeks: int = SHOW_WEEKS) -> dict:
    """{player: {"fut": trend, "opt": trend, "weeks": rows, "days": day_rows}} on data <= as_of; {"error": ...} instead of raising."""
    try:
        got = _load(as_of)
    except Exception as exc:                                # noqa: BLE001
        return {"error": f"Could not read participant data: {exc}"}
    if got is None:
        return {"error": "No participant or Nifty data on or before that date."}
    wide, px, exp = got
    fr = build(wide, exp)
    if not len(fr["FII", "fut"]):
        return {"error": "No participant rows on a Nifty session."}
    out = {}
    for p in PLAYER_ORDER:
        lv = _levels(wide, fr, p)
        now = {b: trend_now(lv[b]) for b in lv}
        if "start" in now["fut"]:
            now["fut"]["lot"] = lot_change(pd.Timestamp(now["fut"]["start"]), fr[p, "fut"].index[-1])
        rows = weekly_rows(wide, fr, px, exp, p, weeks)
        out[p] = now | {"weeks": rows, "days": day_rows(wide, fr, px, exp, p, rows)}
    return out
