"""
Index Performance, week by week: what happened in one index's futures and options, and is the main move
still being built or being undone? The index version of player_weekly.py (same window and stages).

A week runs from one Nifty expiry to the next (user, 31 Dec 2026): Wednesday to Tuesday, and Friday to Thursday up to
28 Aug 2025, when Nifty expired on Thursdays (`week_to`). A holiday on the expiry day pulls the expiry forward to the
session before it, which is then the week's last one, so the calendar needs no list of expiries. One clock for all indices.
A contract that settles leaves open interest at that close (`all_months`): the week that ends there carries the whole
roll, and the next one starts clean.

A player has a net position. A market does not: every contract has a buyer and a seller. So here:

    futures  side = the index's own weekly move against its usual weekly move of the past year
             who  = did open interest of all months really rise or fall? In a week with a monthly settlement
                    the roll takes it down and in the week after positions are reopened (it rose in 76% of them,
                    4 indices, 2022-26), so there it is judged against the usual change (`roll_usual`).
                    "" = open interest does not say.
                    From the third week after a settlement no yardstick beats "no change", so none is used there.
    options  every session, each strike within NEAR of the index: open interest change x premium change =
             bought / sold / closed (options_board.apply_states). Contracts helping the index up minus those
             pushing it down, summed over the week; side at +-15% as in 'Positions say' (options_stance).
             A contract is not read on its own expiry day.

Main trend = a swing that holds until it is undone or its peak is over WINDOW weeks old
(player_weekly.anchored_frame; until 27 Dec 2026 it was re-read from a sliding window every week, and changed side
when an old high or low merely left the view): futures on the index level, options on the running
total of the weekly net. Stages as in player_weekly. A swing under half its usual size = no clear trend.
Only data up to the day read is used. What a stage has been worth: STUDY (scripts/study_index_weekly.py).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import options_board as ob
from src.analytics import player_weekly as pw
from src.analytics.expiry_week import bounds, no_session, week_to
from src.analytics.options_stance import FLOW_CUT, FLOW_LOTS
from src.analytics.player_stance import Z_MIN, Z_WIN

SHOW_WEEKS = 12             # rows in the weekly table (user, 27 Dec 2026); Big Players has its own (player_weekly)
NEAR = 0.05                 # strikes within 5% of the index: the widest agreement with 'Positions say'
DAY_OI = fs.LEAN_OI / 5 ** 0.5   # one day: the weekly 3% scaled to a day (Nifty moves about 2% on a typical one)
ROLL_DEAD = 0.10            # a week judged against its usual must beat it by more than the usual's own typical miss
ROLL_N, ROLL_MIN = 12, 4    # past cycles behind the usual change
LEG_WIN, LEG_MIN = 52, 13   # weeks behind the usual share of each kind of option trade
BACK_DAYS = 7 * (pw.SIZE_WIN + pw.WINDOW + 4)
# leg: (option side, sign in the bullish net, words when it grows, words when it shrinks)
LEGS = {"cb": ("CE", 1, "more calls bought", "fewer calls bought"),
        "cs": ("CE", -1, "more calls sold", "fewer calls sold"),
        "pb": ("PE", -1, "more puts bought", "fewer puts bought"),
        "ps": ("PE", 1, "more puts sold", "fewer puts sold")}

_FLOW_SQL = """
WITH x AS (SELECT trade_date d, MAX(close_val) spot FROM index_data
           WHERE index_name = ? AND trade_date BETWEEN ? AND ? GROUP BY 1),
ses AS (SELECT d, LAG(d) OVER (ORDER BY d) p FROM x),
o AS (SELECT f.trade_date d, f.expiry_date e, f.strike_price k, f.option_type s, MAX(f.close_price) px,
             MAX(f.contracts) v, MAX(f.open_interest) oi, MAX(f.chg_in_oi) c, MAX(x.spot) spot
      FROM fno_bhavcopy f JOIN x ON x.d = f.trade_date
      WHERE f.symbol = ? AND f.instrument = 'OPTIDX' AND f.option_type IN ('CE', 'PE')
        AND f.trade_date BETWEEN ? AND ? AND ABS(f.strike_price / x.spot - 1) <= 0.25 GROUP BY 1, 2, 3, 4),
l AS (SELECT *, LAG(d) OVER w d0, LAG(px) OVER w px0, LAG(v) OVER w v0, LAG(oi) OVER w oi0
      FROM o WINDOW w AS (PARTITION BY e, s, k ORDER BY d)),
m AS (SELECT l.d, l.s, l.e, l.oi, CASE WHEN l.d0 = ses.p THEN l.oi - l.oi0 ELSE l.c END q,
             CASE WHEN l.d0 = ses.p AND l.v > 0 AND l.v0 > 0 AND l.px > 0 AND l.px0 > 0 THEN l.px - l.px0 END dp
      FROM l JOIN ses ON ses.d = l.d WHERE l.e > l.d AND ABS(l.k / l.spot - 1) <= ?)
SELECT d, e, s,
       SUM(CASE WHEN dp > 0 AND q > 0 THEN q ELSE 0 END) buy_in, SUM(CASE WHEN dp < 0 AND q < 0 THEN -q ELSE 0 END) buy_out,
       SUM(CASE WHEN dp < 0 AND q > 0 THEN q ELSE 0 END) sell_in, SUM(CASE WHEN dp > 0 AND q < 0 THEN -q ELSE 0 END) sell_out
FROM m WHERE q IS NOT NULL AND GREATEST(oi, oi - q) > 0 AND ABS(q) >= ? * GREATEST(oi, oi - q)
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"""


def all_months(panel: pd.DataFrame, symbol: str, day=None) -> pd.DataFrame:
    """The index's ALL MONTHS rows up to `day`, without the contracts that settled at a row's own close: the panel still
    counts them that evening. `gone` = how many those were."""
    x = panel[(panel["symbol"] == symbol) & panel["slot"].isin(["all", fs.SETTLED])]
    x = x if day is None else x[x["trade_date"] <= pd.Timestamp(day)]
    f, z = x[x["slot"] == "all"], x[x["slot"] == fs.SETTLED]
    gone = f["trade_date"].map(z.groupby("trade_date")["oi"].sum()).fillna(0.0).astype(float)
    return f.assign(gone=gone, oi=f["oi"].astype(float) - gone)


def _log_chg(oi: pd.Series) -> pd.Series:
    """Log change since the row before; none from or to an empty book (Midcap 2022: no other month was open)."""
    return np.log(oi.where(oi > 0)).diff()


def option_flows(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Session x leg (cb, cs, pb, ps: opened minus closed, in shares) and `n` = everything that changed hands."""
    return flows_by_expiry(symbol, start, end).groupby(level="d").sum()


def flows_by_expiry(symbol: str, start: date, end: date) -> pd.DataFrame:
    """`option_flows` with one row per session and expiry (index d, e)."""
    from src.data.repository import query_dataframe
    r = query_dataframe(_FLOW_SQL, [ob.INDEX_NAME[symbol], start, end, symbol, start, end, NEAR, ob.OI_FLOOR])
    if r is None or r.empty:
        return pd.DataFrame(columns=[*LEGS, "n"], dtype=float,
                            index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([])] * 2, names=["d", "e"]))
    r["d"], r["e"] = pd.to_datetime(r["d"]), pd.to_datetime(r["e"])
    r["n"] = r[["buy_in", "buy_out", "sell_in", "sell_out"]].sum(axis=1)
    r["b"], r["w"] = r["buy_in"] - r["buy_out"], r["sell_in"] - r["sell_out"]
    t = r.pivot(index=["d", "e"], columns="s", values=["b", "w", "n"]).astype(float).fillna(0.0)
    g = lambda c, s: t[c, s] if (c, s) in t else pd.Series(0.0, index=t.index)                   # noqa: E731
    return pd.DataFrame({"cb": g("b", "CE"), "cs": g("w", "CE"), "pb": g("b", "PE"), "ps": g("w", "PE"),
                         "n": g("n", "CE") + g("n", "PE")})


def roll_usual(f: pd.DataFrame) -> pd.DataFrame:
    """Per week: `roll` = a monthly contract settled in it or in the week before, `usual` = the log change of open interest
    normal for those sessions: each session's median change at the same sessions-to-expiry over the last ROLL_N cycles.
    Past cycles only."""
    dl = _log_chg(f["oi"].astype(float)).to_numpy()
    past, u = {}, np.full(len(f), np.nan)
    for i, k in enumerate(f["lf"].astype(int)):
        h = past.setdefault(k, [])
        if len(h) >= ROLL_MIN:
            u[i] = np.median(h[-ROLL_N:])
        if np.isfinite(dl[i]):
            h.append(dl[i])
    d = pd.DataFrame({"u": u, "roll": f["settle"].astype(bool).to_numpy()}, index=f.index).groupby(week_to(f.index))
    roll = d["roll"].any()
    return pd.DataFrame({"usual": d["u"].apply(lambda x: x.sum(skipna=False)), "roll": roll | roll.shift(fill_value=False)})


def weekly(fut: pd.DataFrame, close: pd.Series, flows: pd.DataFrame, lot: float) -> pd.DataFrame:
    """One row per week, indexed by its last futures session.

    `fut` = `all_months` (trade_date, oi, lf, settle)."""
    f = fut.sort_values("trade_date").set_index("trade_date")
    wk = week_to(f.index)
    ends = pd.DatetimeIndex(pd.Series(f.index, index=f.index).groupby(wk).last().to_numpy())
    w = pd.DataFrame(index=ends)
    w["sessions"] = f.groupby(wk).size().to_numpy()
    w["expiry"] = f["settle"].astype(bool).groupby(wk).any().to_numpy()
    w["gap"] = pd.Series(ends, index=ends).diff().dt.days.gt(11)
    w["close"] = close.reindex(ends).astype(float)
    w["ret"], w["pts"] = 100 * w["close"].pct_change(fill_method=None), w["close"].diff()
    w["side"] = pw._side(w["ret"])
    oi, r = f["oi"].reindex(ends).astype(float), roll_usual(f)
    w["oi"], w["oi_chg"] = oi / lot, oi.diff() / lot
    roll = pd.Series(r["roll"].to_numpy(), index=ends)
    usual = pd.Series(r["usual"].to_numpy(dtype=float), index=ends).where(roll)
    w["oi_usual"] = oi.shift() * (np.exp(usual) - 1) / lot                       # settlement week and the one after
    ex = _log_chg(oi) - usual.where(roll, 0.0)
    w["who"] = _who(w["side"], ex, np.where(roll, ROLL_DEAD, fs.LEAN_OI))
    q = flows.groupby(week_to(flows.index)).sum().reindex(week_to(ends)) if len(flows) else \
        pd.DataFrame(np.nan, index=ends, columns=[*LEGS, "n"])
    for c in q:
        w[c] = q[c].to_numpy(dtype=float) / lot
    w["net"] = sum(LEGS[k][1] * w[k] for k in LEGS)
    w["share"] = w["net"] / w["n"].where(w["n"] >= FLOW_LOTS)
    for k in LEGS:                                    # each kind's usual share of the trades, earlier weeks only
        w["u_" + k] = (w[k] / w["n"].where(w["n"] >= FLOW_LOTS)).shift().rolling(LEG_WIN, min_periods=LEG_MIN).mean()
    w["opt"] = _lean(w)
    return w


def contracts(panel: pd.DataFrame, lot: float) -> pd.DataFrame:
    """Session x expiry: open interest of each futures month, in contracts. `panel` = the index's rows. A month
    that settled at a session's own close is not open any more (as in `all_months`)."""
    x = panel[panel["slot"].isin(fs.SLOTS[1:]) & panel["expiry"].notna()]
    return x.pivot_table(index="trade_date", columns="expiry", values="oi", aggfunc="max", observed=True) / lot


def by_month(m: pd.DataFrame, a, b, total: float | None, before: float | None) -> list[dict]:
    """Open interest at the close of `b` split by futures month, and each month's change since the close of `a`. Matched by
    contract, not by near / next: after a settlement the old next month IS the near one, and that is not a rise. A month
    that settled in between lost all it had. `total`, `before` = all months at b and a, so the changes add up to the
    table's; what near, next and far leave out (four Midcap days of 2022) is its own line."""
    if b not in m.index:
        return []
    now = m.loc[b].dropna()
    old = m.loc[a].dropna() if a in m.index else None
    out = [{"month": k, "expiry": e.date(), "oi": float(now[e]),
            "chg": None if old is None else float(now[e] - old.get(e, 0.0))} for k, e in zip(("near", "next", "far"), sorted(now.index))]
    if old is None:
        return out
    gone = [{"month": "settled", "expiry": e.date(), "oi": 0.0, "chg": -float(old[e])}
            for e in sorted(old.index) if e not in now.index]
    rest = [(total or 0) - now.sum(), (total or 0) - (before or 0) - (now.sum() - old.sum())]
    other = [{"month": "other", "expiry": None, "oi": float(rest[0]), "chg": float(rest[1])}]
    return out + gone + (other if total is not None and before is not None and max(map(abs, rest)) > 0.5 else [])


def monthly_expiries(futures, options) -> set:
    """Which option expiries are the monthly ones: the futures' own dates; past the last listed future, the month's last
    expiry. Not 'the last Tuesday': a holiday moved the monthly contract of November 2026 to Monday the 23rd."""
    fut = {pd.Timestamp(e) for e in futures}
    held, last = {(e.year, e.month) for e in fut}, {}
    for e in sorted(pd.Timestamp(e) for e in options):
        last[e.year, e.month] = e
    return {e.date() for e in fut} | {e.date() for k, e in last.items() if k not in held}


def by_expiry(x: pd.DataFrame, weeks: bool = False) -> dict:
    """{session, or the `week_to` of each week: [(expiry, bullish minus bearish, all that changed hands), ...]} in shares, nearest
    expiry first. The rows of one key add up to that session's or week's `share`."""
    if x.empty:
        return {}
    d = x.index.get_level_values("d")
    g = pd.DataFrame({"net": sum(LEGS[k][1] * x[k] for k in LEGS), "n": x["n"]}).groupby(
        [week_to(d) if weeks else d, x.index.get_level_values("e")]).sum()
    out = {}
    for (k, e), net, n in zip(g.index, g["net"].to_numpy(), g["n"].to_numpy()):
        if n > 0:
            out.setdefault(k, []).append((e, float(net), float(n)))
    return out


def trades(r: pd.Series, exp: list, lot: float, monthly: set) -> dict | None:
    """What one row's Options net is made of, in contracts: the four kinds of trade (with their usual part of the net over
    the past year) and the expiries. None when nothing changed hands."""
    if not r["n"] > 0:
        return None
    return {"n": float(r["n"]),
            "legs": [{"leg": k, "q": float(r[k]), "usual": pw._v(sign * r["u_" + k])} for k, (_, sign, _, _) in LEGS.items()],
            "exp": [{"expiry": e.date(), "monthly": e.date() in monthly, "net": net / lot, "n": n / lot} for e, net, n in exp]}


def _who(side: pd.Series, chg: pd.Series, dead) -> np.ndarray:
    up, dn = side.eq("up"), side.eq("down")
    return np.select([chg.isna() | ~(up | dn) | (chg.abs() <= dead), up & (chg > 0), up, chg > 0],
                     ["", "new longs", "shorts closing", "new shorts"], "longs closing")


def daily(fut: pd.DataFrame, close: pd.Series, flows: pd.DataFrame, lot: float) -> pd.DataFrame:
    """One row per session, the same reading as `weekly` for a single day.

    who: on a settlement day the settled month leaves and what was rolled opens in the next one, and on the day after
    positions are still being reopened (open interest rose on about 3 of 4, 2022-26), so neither day names anybody.
    `left` = contracts that dropped out by settling at that close."""
    f = fut.sort_values("trade_date").set_index("trade_date")
    d = pd.DataFrame(index=close.index.union(f.index))
    d["file"] = d.index.isin(f.index)
    c = close.reindex(d.index).astype(float)
    d["ret"], d["pts"] = 100 * c.pct_change(fill_method=None), c.diff()
    d["side"] = pw._side(d["ret"], Z_WIN, Z_MIN)
    oi, settle = f["oi"].astype(float), f["settle"].astype(bool)
    chg, after = oi.diff(), settle.shift(fill_value=False)
    d["oi"], d["oi_chg"] = oi / lot, chg / lot
    d["left"] = f["gone"].astype(float).where(settle) / lot
    d["settle"], d["after"] = settle.reindex(d.index, fill_value=False), after.reindex(d.index, fill_value=False)
    d["who"] = np.where(d["settle"] | d["after"], "", _who(d["side"], _log_chg(oi).reindex(d.index), DAY_OI))
    # 2+ = the session before had no F&O file, so the change covers more than this day
    pos = pd.Series(np.arange(len(d)), index=d.index)[d["file"]]
    d["span"] = pos.diff().reindex(d.index)
    for c in [*LEGS, "n"]:
        d[c] = (flows[c].reindex(d.index).astype(float) if c in flows else np.nan) / lot
    d["share"] = sum(LEGS[k][1] * d[k] for k in LEGS) / d["n"].where(d["n"] >= FLOW_LOTS)
    d["opt"] = _lean(d)
    return d


def _lean(x: pd.DataFrame) -> np.ndarray:
    return np.select([x["n"].isna(), x["share"].isna(), x["share"] >= FLOW_CUT, x["share"] <= -FLOW_CUT],
                     ["no data", "quiet", "up", "down"], "flat")


def reason(x: pd.DataFrame, side: str) -> str | None:
    """The most unusual kind of option trade that pushed towards `side`."""
    s = {"up": 1, "down": -1}.get(side)
    return next((r["what"] for r in legs_moved(x) if r["push"] * s > 0), None) if s else None


def reasons(x: pd.DataFrame) -> list:
    """`reason` of every row on its own, in one go (a long table holds over a thousand days)."""
    share = pd.DataFrame({k: 100 * (x[k] - x["u_" + k] * x["n"]) / x["n"].where(x["n"] > 0) for k in LEGS})
    side = x["opt"].map({"up": 1.0, "down": -1.0}).to_numpy(dtype=float)
    push = share.to_numpy(dtype=float) * np.array([LEGS[k][1] for k in LEGS]) * side[:, None]
    out = []
    for p, v in zip(push, share.to_numpy(dtype=float)):
        j = int(np.argmax(p)) if np.isfinite(p).all() else None
        out.append(None if j is None or p[j] <= 0 else list(LEGS.values())[j][2 if v[j] > 0 else 3])
    return out


def day_rows(d: pd.DataFrame, w: pd.DataFrame, weeks: list[dict], exp: dict | None = None, lot: float = 1.0,
             monthly: set = frozenset()) -> dict:
    """{week end: {"rows": its sessions oldest first, "closed": weekdays without one, "to_come": still ahead}}.
    The open-interest changes of the days add up to the week's."""
    last, out = d.index[-1].date(), {}
    if weeks:                                      # each day's reason is judged against its own week's usual shares
        d = d[d.index >= pd.Timestamp(weeks[-1]["from"])]
        u = w[["u_" + c for c in LEGS]].set_axis(week_to(w.index)).reindex(week_to(d.index)).set_axis(d.index)
        d = d.assign(**u)
        d["why"] = reasons(d)
        parts = {i: trades(r, exp.get(i, []), lot, monthly) for i, r in d.iterrows()} if exp is not None else {}
    for k in weeks:
        x = d[(d.index >= pd.Timestamp(k["from"])) & (d.index <= pd.Timestamp(k["to"]))]
        rows = [{"day": i.date(), "file": bool(r["file"]), "fut": r["side"], "who": r["who"], "settle": bool(r["settle"]),
                 "after": bool(r["after"]), "opt": r["opt"], "span": 1 if pd.isna(r["span"]) else int(r["span"]),
                 "why": r["why"] if isinstance(r["why"], str) else None, "trades": parts.get(i)}
                | {c: pw._v(r[c]) for c in ("ret", "pts", "oi", "oi_chg", "left", "share")} for i, r in x.iterrows()]
        out[k["end"]] = {"rows": rows} | no_session(k["from"], k["to"], {r["day"] for r in rows}, k["open"], last)
    return out


def legs_moved(w: pd.DataFrame) -> list[dict]:
    """What was unusual in the option trades of the given weeks: each kind's share of all trades minus its usual share
    (% points), the biggest first; "push" = effect on the bullish side. Against the usual because selling always leads:
    premiums decay, so the raw biggest kind was "calls sold" in every bearish week and "puts sold" in every bullish one."""
    w, out = w[w["u_cb"].notna() & w["n"].gt(0)], []
    if w.empty:
        return []
    for k, (_, sign, grew, shrank) in LEGS.items():
        x = 100 * float((w[k] - w["u_" + k] * w["n"]).sum() / w["n"].sum())
        out.append({"what": grew if x > 0 else shrank, "size": abs(x), "push": sign * x})
    return sorted(out, key=lambda r: -r["size"])


def trend_frame(level: pd.Series, scale: pd.Series) -> pd.DataFrame:
    """player_weekly's stages, the swing judged against its usual size AFTER dividing by `scale` (index level /
    contracts traded in the window): an index at twice the level or half the contracts is not a bigger trend."""
    t = pw.anchored_frame(level)
    rel = (t["size"] / scale.where(scale > 0)).where(t["side"] != 0)
    usual = rel.rolling(pw.SIZE_WIN, min_periods=pw.SIZE_MIN).median()
    t["stage"] = np.select([usual.isna(), t["side"].eq(0) | (rel < pw.QUIET * usual), t["back"] < pw.WEAK,
                            t["back"] < pw.TURN], ["no data", "none", "building", "weakening"], "turning")
    return t


def levels(w: pd.DataFrame) -> dict:
    """{book: (weekly level, scale)}"""
    run = w["net"].fillna(0.0).cumsum().where(w["net"].notna())
    return {"fut": (w["close"], w["close"]), "opt": (run, w["n"].rolling(pw.WINDOW, min_periods=pw.WINDOW).sum())}


def trend_now(w: pd.DataFrame, book: str) -> dict:
    level, scale = levels(w)[book]
    ok = level.notna()
    if not len(level) or not ok.iloc[-1]:
        return {"stage": "no data"}
    level, scale = level[ok], scale[ok]
    t = trend_frame(level, scale)
    r = t.iloc[-1]
    if r["stage"] == "no data" or not r["side"]:
        return {"stage": r["stage"]}
    s, k = int(r["start_i"]), int(r["peak_i"])
    a, b = level.index[s], level.index[k]
    made, undone = w[(w.index > a) & (w.index <= b)], w[w.index > b]
    out = {"stage": r["stage"], "side": "up" if r["side"] > 0 else "down", "back": float(r["back"]), "start": a.date(),
           "peak": b.date(), "start_v": float(level.iloc[s]), "peak_v": float(level.iloc[k]),
           "now_v": float(level.iloc[-1]), "since_peak": len(level) - 1 - k,
           # the week before the start was further out still: the look-back ended there, the swing did not begin there
           "edge": bool(s > 0 and r["side"] * (level.iloc[s - 1] - level.iloc[s]) < 0),
           # the side changed this week because the old peak got too old, not because the swing was undone
           "slid": bool(len(t) > 1 and t["side"].iloc[-2] == -r["side"] and k != len(level) - 1)}
    if book == "fut":
        tally = lambda x, side: {"weeks": len(x), "side": int(x["side"].eq(side).sum()),              # noqa: E731
                                 "who": x.loc[x["side"].eq(side), "who"].replace("", np.nan).value_counts().to_dict()}
        other = "down" if out["side"] == "up" else "up"
        return out | {"made": tally(made, out["side"]), "undone": tally(undone, other)}
    return out | {"made": legs_moved(made), "undone": legs_moved(undone)}


def get_index_weekly(day: date, symbol: str, panel: pd.DataFrame, lot: float | None, weeks: int = SHOW_WEEKS) -> dict:
    """{"fut": trend, "opt": trend, "weeks": rows newest first, "days": day_rows} on data <= day; {"error": ...} when there is none."""
    from src.data.repository import query_dataframe
    d1 = pd.Timestamp(day)
    # a longer table reads further back, so its oldest week still has a full year of option trades behind its reason
    d0 = (d1 - timedelta(days=max(BACK_DAYS, 7 * (weeks + LEG_WIN + 2))))
    d0 = bounds(d0)["from"]                         # options only (the slow read), from a week's start: no half week
    f = all_months(panel, symbol, d1)
    if f.empty:
        return {"error": f"No futures on or before {day:%d %b %Y}."}
    last = f["trade_date"].max()
    c = query_dataframe("SELECT trade_date, MAX(close_val) c FROM index_data WHERE index_name = ? AND trade_date "
                        "BETWEEN ? AND ? GROUP BY 1 ORDER BY 1", [ob.INDEX_NAME[symbol], f["trade_date"].min().date(), day])
    close = pd.Series(c["c"].to_numpy(dtype=float), index=pd.to_datetime(c["trade_date"])) if len(c) else pd.Series(dtype=float)
    if last not in close.index:
        return {"error": f"The index close of {last:%d %b %Y} is not loaded yet, so the weeks cannot be read."}
    fe = flows_by_expiry(symbol, d0, day)
    flows, wk_exp = fe.groupby(level="d").sum(), by_expiry(fe, weeks=True)
    w, d = (read(f, close, flows, float(lot or 1)) for read in (weekly, daily))
    m, rows = contracts(panel[(panel["symbol"] == symbol) & (panel["trade_date"] <= d1)], float(lot or 1)), []
    monthly = monthly_expiries(m.columns, fe.index.unique("e"))
    for i in range(len(w) - 1, max(len(w) - 1 - weeks, 0), -1):
        r = w.iloc[i]
        side, span = r["opt"], bounds(w.index[i])
        rows.append(span | {"end": w.index[i].date(), "sessions": int(r["sessions"]), "expiry": bool(r["expiry"]),
                     "gap": bool(r["gap"]), "open": i == len(w) - 1 and pw._week_open(w.index[i], span["to"]),
                     "fut": r["side"], "who": r["who"], "why": reason(w.iloc[[i]], side), "opt": side}
                    | {k: pw._v(r[k]) for k in ("oi", "oi_chg", "oi_usual", "share", "ret", "pts")}
                    | {"months": by_month(m, w.index[i - 1], w.index[i], r["oi"], w["oi"].iloc[i - 1]),
                       "trades": trades(r, wk_exp.get(pd.Timestamp(span["to"]), []), float(lot or 1), monthly)})
    days, had = day_rows(d, w, rows, by_expiry(fe), float(lot or 1), monthly), d.index[d["file"]]
    listed = {e.date() for e in fe.index.unique("e")}
    for x in (x for v in days.values() for x in v["rows"] if x["file"]):
        b = pd.Timestamp(x["day"])
        i = had.get_loc(b)
        x["last"] = x["day"] in listed             # an option expired that day: it is left out of the day's trades
        x["months"] = by_month(m, had[i - 1] if i else None, b, d["oi"][b], d["oi"].iloc[d.index.get_loc(had[i - 1])] if i else None)
    return {"weeks": rows, "days": days} | {b: trend_now(w, b) for b in ("fut", "opt")}
