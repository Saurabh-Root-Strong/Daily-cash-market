"""
Week by week: is a player's main position still being built, or being taken apart?

Big positions are opened and closed over weeks, so one session says little. For each player:

    futures  = net index futures (longs - shorts), contracts in the lot size of the last day
    options  = bullish minus bearish side, % of all open index-option contracts, 5-session sums
               (raw option contracts are mostly weekly settlement: see player_stance.py)

read at the last session of each week. A week runs from one Nifty expiry to the next (expiry_week.py: Wednesday to
Tuesday, Friday to Thursday up to 28 Aug 2025; Monday to Sunday until 31 Dec 2026), so a week holds one weekly expiry,
at its end, and every week end is read just after the settled contracts have left. The "main trend" runs from a start to a peak. It begins as the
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
from src.analytics.expiry_week import bounds, no_session, week_to
from src.analytics.player_legs import LEGS
from src.analytics.player_stance import DEAD, OPT_EXPIRY_DROP, Z_MIN, Z_WIN, build, fut_settled
from src.analytics.player_traded import load_traded, split

WINDOW = 13                 # weeks: one quarter
SHOW_WEEKS = 12             # rows in the weekly table by default (user, 27 Dec 2026)
WEAK, TURN = 0.15, 0.50
SIZE_WIN, SIZE_MIN = 104, 26
QUIET = 0.5                 # of the usual swing size
WK_WIN, WK_MIN = 52, 26     # a week's change is judged against the past year of weekly changes
# scripts/study_player_weekly.py, 31 Dec 2026, on expiry weeks. How often a stage goes on to undo the whole move is counted live, on
# weeks up to the day read (`odds`); CHANCE is the same count on the players' own weekly changes in shuffled order.
# WEAKENING is above it for futures (46-52 against 32-33, p 0.00-0.04; the players mirror each other, so not three
# separate proofs), not clearly for options (38-40 against 32-33). TURNING is not above it (52-69 against 59-63).
CHANCE = {"weakening": 33, "turning": 61}
ODDS_PLAYERS, ODDS_MIN = ("FII", "Pro", "Client"), 20
HOW = {"LB": ("up", "new longs"), "SC": ("up", "shorts closing"),
       "SB": ("down", "new shorts"), "LU": ("down", "longs closing")}


def week_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each expiry week (a holiday week simply has fewer sessions)."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(week_to(idx)).last().to_numpy())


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


def _week_open(last: pd.Timestamp, to: date | None = None) -> bool:
    """True when a session is still to come in last's week, which ends on `to` (none = its Sunday). Held sessions decide where they are known: the
    holiday file misses 22 holidays of 2021-24. The calendar is public beforehand, so this is not look-ahead."""
    from src.analytics.options_board import _holidays, _session_days
    d = last.date()
    to = to or d + timedelta(days=6 - d.weekday())
    later = [x for x in _session_days() if x > d]
    if later:
        return min(later) <= to
    off = _holidays()
    ahead = [d + timedelta(days=k) for k in range(1, (to - d).days + 1)]
    return any(x.weekday() < 5 and x not in off for x in ahead)


def _side(chg: pd.Series, win: int = WK_WIN, least: int = WK_MIN) -> pd.Series:
    """up / down / flat for each change, against the usual change of the past year."""
    z = chg / np.sqrt((chg ** 2).rolling(win, min_periods=least).mean())
    return pd.Series(np.select([z.isna(), z > DEAD, z < -DEAD], ["no data", "up", "down"], "flat"), index=chg.index)


def option_trades(wide: dict, ok: pd.Series) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(sessions x (player, leg): contracts in the lot size of the last day, size: the market's usual open book,
    settled: expiring options left the book that evening, which moves every count without a trade)."""
    legs = pd.concat({q: pd.DataFrame({c: _lot_adjust(wide[q][c], OPT_LOT_STEPS).where(ok) for c in LEGS["opt"]})
                      for q in PLAYER_ORDER}, axis=1)
    longs = ["opt_idx_call_long", "opt_idx_put_long"]
    size = sum(legs[q][longs].sum(axis=1, min_count=2) for q in PLAYER_ORDER).rolling(21, min_periods=5).mean()
    book = sum(wide[q][longs].sum(axis=1, min_count=2) for q in PLAYER_ORDER)
    return legs, size, 100 * book.pct_change(fill_method=None) <= OPT_EXPIRY_DROP


def _pushed(parts: pd.Series, side: str) -> str | None:
    """The biggest reason for the side, from each option leg's change."""
    s = {"up": 1, "down": -1}.get(side, 0)
    got = [(abs(v), up if v > 0 else down) for k, v in parts.items()
           for sign, up, down in [LEGS["opt"][k]] if sign * s * v > 0]
    return max(got)[1] if got else None


def weekly_rows(wide: dict, fr: dict, px: pd.DataFrame, exp: pd.DatetimeIndex, p: str, n: int = SHOW_WEEKS,
                files: dict | None = None) -> list[dict]:
    """The last n weeks, newest first. A week is read at its last session with a complete futures file.
    `files` = load_traded's answer: splits each net change into traded and expired (player_traded.py).

    fut = "expiry" (no side): the week's side came only from contracts expiring; on its trading days the player went
    the other way (46% of Pro's monthly-expiry weeks with a side since 2018, 29% of FII's).

    opt = contracts really added or cut on the week's trading days (bullish minus bearish legs, as in day_rows), the
    evenings on which options settled left out, against the player's usual week. Until 31 Dec 2026 it was the change of
    the 5-session share: the one evening after a monthly expiry pulls FII's share down, so its monthly-expiry weeks
    read BEARISH 49 / BULLISH 27 and the weeks after 33 / 47. In contracts: 41 / 40 and 43 / 40. The share also carried
    over part of the week before."""
    w, ok = wide[p], fr[p, "fut"]["ok"]
    ends = week_ends(ok.index[ok])
    if len(ends) < 2:
        return []
    L, S = (_lot_adjust(w[c]).reindex(ends) for c in ("fut_idx_long", "fut_idx_short"))
    net = L - S
    settled = fut_settled(wide, ok, exp)
    daily = (_lot_adjust(w["fut_idx_long"]) - _lot_adjust(w["fut_idx_short"])).where(ok).dropna().diff()
    traded = daily.mask(settled.reindex(daily.index), 0.0).cumsum().reindex(ends).diff()
    legs, size, off = option_trades(wide, fr[p, "opt"]["ok"])
    moves = legs[p].ffill().diff().div(size.ffill(), axis=0).mask(off, 0.0)
    moves = moves.groupby(week_to(moves.index)).sum(min_count=1).reindex(week_to(ends)).set_axis(ends)
    flow = sum(sign * moves[c] for c, (sign, _, _) in LEGS["opt"].items())
    fut_side, opt_side = _side(net.diff()), _side(flow)
    # why: each leg against its own usual week. Positions open all week long and selling leads, so the plain biggest leg
    # was "more calls sold" / "more puts sold" in nearly every week
    odd = moves - moves.rolling(WK_WIN, min_periods=WK_MIN).mean()
    nifty = 100 * px["close_val"].reindex(ends).pct_change(fill_method=None)
    count = pd.Series(1, index=ok.index).groupby(week_to(ok.index)).sum().reindex(week_to(ends))   # a week with no file has no row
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
        span = bounds(b)
        is_open = i == len(ends) - 1 and _week_open(b, span["to"])
        why = None if is_open else _pushed(odd.iloc[i], opt_side.iloc[i])       # two sessions are "fewer" than any full week
        out.append({**span, "open": is_open, "prev": a.date(), "end": b.date(), "sessions": int(count.iloc[i]), "expiry": expiry,
                    "gap": (b - a).days > 11, "lot": lot_change(a, b),
                    "long_chg": _v(L.iloc[i] - L.iloc[i - 1]), "short_chg": _v(S.iloc[i] - S.iloc[i - 1]),
                    "net_chg": _v(net.iloc[i] - net.iloc[i - 1]), "net": _v(net.iloc[i]),
                    "fut": side, "how": how, "opt": opt_side.iloc[i], "why": why or _pushed(moves.iloc[i], opt_side.iloc[i]), "nifty": _v(nifty.iloc[i])}
                   | split(files, p, a, b, _v(net.iloc[i] - net.iloc[i - 1])))
    return out


def day_rows(wide: dict, fr: dict, px: pd.DataFrame, exp: pd.DatetimeIndex, p: str, weeks: list[dict],
             files: dict | None = None) -> dict:
    """{week end: the week's sessions, oldest first}. The futures changes of a week add up to its weekly row.

    Options are the contracts really added or cut that day (bullish minus bearish legs), against the player's usual
    day. Not the change of its share: after each weekly expiry the whole market's book refills,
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
    legs, size, settled = option_trades(wide, fr[p, "opt"]["ok"])
    legs = legs[p]
    d_opt = sum(sign * legs[c] for c, (sign, _, _) in LEGS["opt"].items()).diff()
    opt = _side((d_opt / size).mask(settled), Z_WIN, Z_MIN)
    nifty = 100 * px["close_val"].pct_change(fill_method=None)
    pos = {d: i for i, d in enumerate(px.index)}
    out = {}
    for k in weeks:
        rows = []
        for d in px.index[(px.index >= pd.Timestamp(k["from"])) & (px.index <= pd.Timestamp(k["to"]))]:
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
                why = _pushed(legs.loc[d] - legs.iloc[legs.index.get_loc(d) - 1], o)
                r |= {"long_chg": _v(dl[d]), "short_chg": _v(ds[d]), "net_chg": _v(dn[d]), "net": _v(net[d]),
                      "fut": side, "how": how, "opt": o, "why": why, "lot": lot_change(a, d) if a is not None else "",
                      "span": pos[d] - pos[a] if a is not None else 1}     # 2+ = the day before had no usable file
                r |= split(files, p, a, d, r["net_chg"])
            rows.append(r)
        out[k["end"]] = {"rows": rows} | no_session(k["from"], k["to"], {r["day"] for r in rows}, k["open"], px.index[-1].date())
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
    ok = fr["FII", "fut"]["ok"]
    settled = fut_settled(wide, ok, exp)
    # a big fall of the book is an expiry only on the day itself or the session after it: 31 Mar 2021, four sessions
    # after one, was NSE's year-end file and not contracts expiring
    on = pd.Series(settled.index.isin(exp), index=settled.index)
    settled &= on | on.shift(fill_value=False)
    try:
        files = load_traded(as_of, px.index, ok.index[-1], settled.index[settled].union(exp))
    except Exception:                                       # noqa: BLE001
        files = None                                        # the two columns read "—"; the rest does not need them
    out = {}
    for p in PLAYER_ORDER:
        lv = _levels(wide, fr, p)
        now = {b: trend_now(lv[b]) for b in lv}
        if "start" in now["fut"]:
            now["fut"]["lot"] = lot_change(pd.Timestamp(now["fut"]["start"]), fr[p, "fut"].index[-1])
        rows = weekly_rows(wide, fr, px, exp, p, weeks, files)
        out[p] = now | {"weeks": rows, "days": day_rows(wide, fr, px, exp, p, rows, files)}
    return out
