"""
Index Performance: week by week, then the main trend, under the index's month-by-month table. The index twin of
the Big Players tables (player_weekly_table.py: same chips, colours, stages). Rules: src/analytics/index_weekly.py.
This file only draws.
"""
from __future__ import annotations

import importlib
from datetime import date

import streamlit as st

from src.analytics import index_weekly
from src.analytics.player_weekly import QUIET, TURN, WEAK, WINDOW
from src.dashboard.views.player_weekly_table import STAGE, _monday, _table, week_span, weeks_since, weeks_to_read

index_weekly = importlib.reload(index_weekly)      # the running server re-reads src/dashboard only (see player_weekly_table)

SHOW_WEEKS = index_weekly.SHOW_WEEKS
SIDE = {"fut": {"up": "▲ LONG", "down": "▼ SHORT"}, "opt": {"up": "▲ BULLISH", "down": "▼ BEARISH"}}
# scripts/study_index_weekly.py, 4 indices, 2022 - 24 Dec 2026: {(book, stage): (swings, % undone in full, % by chance)}
STUDY = {("fut", "weakening"): (70, 30, 30), ("fut", "turning"): (39, 64, 58)}
STUDY_END = date(2026, 12, 24)

THIN = 1000                 # futures contracts, all months
W_HELP = {
    "Week": "First to last trading day of the week, and how many trading days it had. Tick a week to open its days right "
            "under it. 'expiry' = the monthly contract settled in that week. 'so far' = the week is not over: after 3 sessions the side "
            "matched the final one only 65% of the time.",
    "Futures: what happened": "**Side** = the index's move that week against its usual weekly move of the past year: "
                              "▲ LONG, ▼ SHORT, small = ■ FLAT.\n\n"
                              "**Second part = who was behind it**, from open interest (all months):\n\n"
                              "- new longs: up, positions opened\n- shorts closing: up, positions closed\n"
                              "- new shorts: down, positions opened\n- longs closing: down, positions closed\n\n"
                              "Opened / closed = open interest changed by over 3%. In an expiry week the roll moves it anyway, so "
                              "there it must beat the usual change by over 8%. Nothing after the side = no clear answer.\n\n"
                              "Every contract has a buyer and a seller, so this is the usual reading of price and open "
                              "interest together, not a count of buyers.",
    "Open interest change": "Futures contracts open at the end of the week minus the week before, all months together, "
                            "in today's lot size. In an expiry week the settled month drops out, so it often falls.",
    "Usual in expiry": "Expiry weeks only: the change normal for that week, from the last 12 expiries. Other weeks have no "
                       "usual: past cycles did not tell what a normal week does.",
    "Open interest": "Futures contracts open at the end of the week, all months together.",
    "Options: what happened": "**Side** = which way the week's option trades leaned: ▲ BULLISH, ▼ BEARISH, ■ FLAT under "
                              "15% either way. **Second part** = what was most unusual about it.\n\n"
                              "- BULLISH: more calls bought, more puts sold, fewer calls sold, fewer puts bought\n"
                              "- BEARISH: more calls sold, more puts bought, fewer calls bought, fewer puts sold\n\n"
                              "More / fewer = against this index's average week of the past year. Selling is always the "
                              "biggest part of option trading, so its plain size would say nothing.\n\n"
                              "Read from each strike within 5% of the index, every session: open interest and premium "
                              "together. Every expiry counts, except a contract on its own last day.\n\n"
                              "It is this calendar week; 'Options stance' above is the last 5 sessions on the 17 strikes "
                              "nearest the index, so the two can differ.",
    "Options net": "Bullish minus bearish contracts, as a share of all that changed hands that week. +100% = all "
                   "bullish, −100% = all bearish.",
    "Index": "The index's move over the same week.",
}
T_HELP = {
    "Book": "Futures = the index's own swing and the futures positions behind it. Options = the running total of bullish minus "
            "bearish option trades.",
    "Main trend": f"**First word + colour = the side** of the big swing. It starts as the biggest swing of the last "
                  f"{WINDOW} weeks and changes side only when all of it is undone, or its peak is more than {WINDOW} weeks "
                  "old.\n\n"
                  "**Second word = is it still alive?** The colour fades as it is undone:\n\n"
                  f"- STILL BUILDING (solid): under {WEAK:.0%} undone\n- WEAKENING (dimmer): {WEAK:.0%} to {TURN:.0%} undone\n"
                  f"- TURNING (faintest): {TURN:.0%} or more undone\n\n"
                  f"NO CLEAR TREND = the swing is under {QUIET:.0%} of its usual size.\n\n"
                  "It covers months. The Futures stance in the table above looks back 21 sessions, about a "
                  "month, so it turns first and the two can show opposite sides. Not a call.",
    "What made the move": "**Futures:** how many weeks of the swing went its way, and who was behind them (count them in the "
                          "weekly table; an older swing needs an earlier 'Show weeks since' date).\n\n**Options:** what was unusual in the trades behind it: % points of all "
                          "trades above or below the usual share of the past year.",
    "What is undoing it": "The same, since the peak, going the other way.",
    "Built": "Futures: the index at the start and at the peak of the swing, week-end closes. 'or earlier' = the swing "
             "starts right at the edge of the 13-week look-back, so it may be older and bigger. Options: from which week to "
             "which, and the net contracts added.",
    "Now": "Futures: the index now. Options: the net contracts traded since the peak.",
    "Given back": "How much of the swing is undone. 0% = at the peak, 100% = all of it.",
    "Weeks since peak": "Weeks since the swing was at its most extreme.",
}


D_HELP = {
    "Day": "One row per trading day of the ticked week. The last row is the whole week, as in the table above.",
    "Futures: what happened": "**Side** = the index's move that day against its usual daily move of the past year; small = "
                              "■ FLAT. **Second part** = who was behind it, when open interest changed by over "
                              f"{index_weekly.DAY_OI:.1%} that day.\n\n"
                              "**expiry day** = the monthly contract settles and positions move to the next one, so nobody is "
                              "named. Not on the day after either: the settled month drops out of the count.",
    "Open interest change": "Futures contracts open at the end of the day minus the day before, all months. The days add up to "
                            "the whole week.",
    "Open interest": "Futures contracts open at the end of the day, all months together.",
    "Options: what happened": "The same reading as the week, for that day alone. It sat on the same side as the index on "
                              "99% of the days when both took a side (2022-26): it repeats the index's move, it does not confirm "
                              "it.",
    "Options net": "Bullish minus bearish contracts, as a share of all that changed hands that day. Busy days count more in "
                   "the whole week, so it is not the average of the days.",
    "Index": "The index's move that day.",
}


def big(x: float) -> str:
    """12,34,567 contracts in words: '12.3 lakh', '2.1 crore'."""
    x = abs(x)
    return f"{x / 1e7:.1f} crore" if x >= 1e7 else f"{x / 1e5:.1f} lakh" if x >= 1e5 else f"{x:,.0f}"


def _n(x) -> str:
    return "—" if x is None else f"{x:+,.0f}"


def _pct(x, d=1) -> str:
    return "—" if x is None else f"{x:+.{d}f}%"


def _fut(k: dict, extra: str = "") -> str:
    side = SIDE["fut"].get(k["fut"], "■ FLAT" if k["fut"] == "flat" else "—")
    return side + (f" · {k['who'] or extra}" if (k["who"] or extra) and side != "—" else "")


def _opt(k: dict) -> str:
    return (SIDE["opt"].get(k["opt"], {"flat": "■ FLAT", "quiet": "· too little traded"}.get(k["opt"], "—"))
            + (f" · {k['why']}" if k["why"] else ""))


def _net(x) -> str:
    return "—" if x is None else f"{int(100 * x):+d}%"


def day_table(d: dict, week: dict, short: str) -> list[dict]:
    """The ticked week's sessions, then `week` = its own row from week_rows as the total."""
    out = []
    for r in d["rows"]:
        row = dict.fromkeys([short if c == "Index" else c for c in D_HELP], "—") | {"Day": f"{r['day']:%a %d %b}", short: _pct(r["ret"])}
        if r["file"]:
            row |= {"Day": row["Day"] + (f" · {r['span']} sessions' change" if r["span"] > 1 else ""),
                    "Futures: what happened": _fut(r, "expiry day" if r["settle"] else ""),
                    "Open interest change": _n(r["oi_chg"]), "Open interest": "—" if r["oi"] is None else f"{r['oi']:,.0f}",
                    "Options: what happened": _opt(r), "Options net": _net(r["share"])}
        else:
            row["Futures: what happened"] = "· no F&O file"
        out.append(row)
    return out + [{c: "Whole week" if c == "Day" else week[c] for c in out[0]}]


def day_text(name: str, d: dict, k: dict) -> list[str]:
    """Which day did most of the move, what the settlement took away, and which weekdays had no session."""
    out, rows = [], [r for r in d["rows"] if r["ret"] is not None]
    if k["fut"] in ("up", "down") and k["ret"] and len(rows) > 1:
        s = 1 if k["ret"] > 0 else -1
        top = max(rows, key=lambda r: s * r["ret"])
        same = sum(s * r["ret"] > 0 for r in rows)
        out.append(f"**Biggest {'up' if s > 0 else 'down'} day: {top['day']:%a %d %b}**, {top['ret']:+.1f}% of the week's "
                   f"{k['ret']:+.1f}%. {name} {'rose' if s > 0 else 'fell'} on {same} of {len(rows)} days"
                   + (", and other days took part of it back." if s * top["ret"] > s * k["ret"] else "."))
    elif k["fut"] == "flat" and len(rows) > 1:
        out.append(f"**A flat week overall:** the days added up to only {k['ret']:+.1f}%, small for {name}.")
    for r in d["rows"]:
        if r["left"] and r["oi_chg"] is not None:
            real = r["oi_chg"] + r["left"]
            out.append(f"{r['day']:%a %d %b}: {r['left']:,.0f} contracts of the settled month dropped out of open interest. "
                       f"Without them it {'rose' if real >= 0 else 'fell'} by {abs(real):,.0f}.")
    for key, word in (("closed", "No trading"), ("to_come", "Still to come")):
        if d[key]:
            out.append(f"{word}: " + ", ".join(f"{x:%a %d %b}" for x in d[key]) + ".")
    return out


def week_rows(weeks: list[dict], days: dict, short: str) -> list[dict]:
    out = []
    for k in weeks:
        out.append({
            "Week": week_span(k, days[k["end"]], k["end"].year != weeks[0]["end"].year) + (" · expiry" if k["expiry"] else ""),
            "Futures: what happened": _fut(k), "Open interest change": _n(k["oi_chg"]), "Usual in expiry": _n(k["oi_usual"]) if k["oi_usual"] is not None else "",
            "Open interest": "—" if k["oi"] is None else f"{k['oi']:,.0f}",
            "Options: what happened": _opt(k), "Options net": _net(k["share"]), short: _pct(k["ret"])})
    return out


def tally(x: dict, side: str) -> str:
    """'7 of 10 weeks up: shorts closing 5, new longs 1, unclear 1'"""
    if not x["weeks"]:
        return "—"
    word = "up" if side == "up" else "down"
    if not x["side"]:
        return f"no clear {word} week, only small moves"
    who = dict(x["who"])
    rest = x["side"] - sum(who.values())
    parts = [f"{w} {n}" for w, n in who.items()] + ([f"unclear {rest}"] if rest else [])
    return f"{x['side']} of {x['weeks']} week{'s' if x['weeks'] != 1 else ''} {word}: " + ", ".join(parts)


def legs(parts: list[dict], side: str) -> str:
    """The two biggest kinds of trades towards `side` """
    s = 1 if side == "up" else -1
    parts = [x for x in parts if x["size"] >= 0.5]
    show = lambda x: f"{x['what']} {x['size']:.0f}%"                                             # noqa: E731
    return " · ".join(show(x) for x in [x for x in parts if x["push"] * s > 0][:2]) or "—"


def trend_rows(v: dict) -> list[dict]:
    out = []
    for b, name in (("fut", "Futures + index"), ("opt", "Index options")):
        t = v[b]
        row = dict.fromkeys(T_HELP, "—") | {"Book": name}
        if t["stage"] == "none":
            row["Main trend"] = "■ NO CLEAR TREND"
        elif t["stage"] in STAGE:
            other = "down" if t["side"] == "up" else "up"
            text = tally if b == "fut" else legs
            net = lambda x: f"net {big(x)} {'bullish' if x > 0 else 'bearish'}"                  # noqa: E731
            first = f"{t['start']:%d %b}" + (" or earlier" if t.get("edge") else "")
            row |= {"Main trend": f"{SIDE[b][t['side']]} · {STAGE[t['stage']]}",
                    "What made the move": text(t["made"], t["side"]),
                    "What is undoing it": text(t["undone"], other) if t["back"] >= 0.01 else "—",
                    "Built": f"{t['start_v']:,.0f} ({first}) → {t['peak_v']:,.0f} ({t['peak']:%d %b})" if b == "fut"
                             else f"{first} → {t['peak']:%d %b} · {net(t['peak_v'] - t['start_v'])}",
                    "Now": f"{t['now_v']:,.0f}" if b == "fut" else
                           net(t["now_v"] - t["peak_v"]) if t["since_peak"] else "at the peak",
                    "Given back": f"{int(100 * t['back'])}%", "Weeks since peak": str(t["since_peak"])}
        out.append(row)
    return out


def sentence(name: str, v: dict, stance: str | None) -> str:
    """The futures trend in plain words; `stance` = the ALL MONTHS futures stance shown above."""
    t = v["fut"]
    if t["stage"] == "no data":
        return "Not enough weekly history on this date for a main trend."
    if t["stage"] == "none":
        return f"**No clear trend:** over the last {WINDOW} weeks {name} has moved far less than it usually does."
    did, undo = ("rose", "given back") if t["side"] == "up" else ("fell", "won back")
    out = (f"**{name} {did} {abs(t['peak_v'] - t['start_v']):,.0f} points from {t['start']:%d %b} to {t['peak']:%d %b}"
           + (f"; {int(100 * t['back'])}% of that has been {undo} since.**" if t["back"] >= 0.01 else " and is at its furthest point now.**"))
    day = v["weeks"][0]["end"] if v.get("weeks") else STUDY_END
    k = STUDY.get(("fut", t["stage"])) if day >= STUDY_END else None      # a back date must not quote its own future
    if k:
        out += (f" After this stage before ({k[0]} swings on 4 indices since 2022), the whole move was undone {k[1]}% of the "
                f"time; luck alone gives {k[2]}%.")
    if t.get("slid"):
        out += (f" The side changed this week because the old peak is now more than {WINDOW} weeks back, so the swing was "
                "read afresh; the old one was not fully undone.")
    if stance in ("long", "short") and (stance == "long") != (t["side"] == "up"):
        out += (f" The Futures stance above says {stance.upper()} because it looks back about one month; this is the "
                f"bigger swing since {t['start']:%d %b}.")
    return out


_WEEK = "ip_open_week"          # ((index, session), week end) of the open week


FIRST_WEEK = date(2022, 7, 4)     # index F&O is on record from January 2022; a label needs half a year of weeks before it
_SINCE = "ip_week_since"          # the picked date; one box for all indices, so changing index keeps the range


def known_weeks(weeks: list[dict], since: date) -> list[dict]:
    """The week holding `since` and every later one, without the oldest weeks that have no side yet."""
    got = weeks_since(weeks, since)
    while got and got[-1]["fut"] == "no data":
        got = got[:-1]
    return got


def _pick_since(sym: str, name: str, v: dict, day: date, lot, latest) -> dict:
    """The date box above the weeks. Empty = the usual last SHOW_WEEKS weeks. Returns the weeks and days to show; the main
    trend is never read from here, so a longer table cannot change it."""
    from src.dashboard.cache.queries import cached_index_weekly
    head, since = st.empty(), None
    if day > FIRST_WEEK:
        old = st.session_state.get(_SINCE)
        if old is not None and not FIRST_WEEK <= old <= day:        # the page moved to a date before the picked one
            st.session_state[_SINCE] = None
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        since = c1.date_input("Show weeks since", value=None, min_value=FIRST_WEEK, max_value=day, key=_SINCE,
                              format="DD/MM/YYYY",
                              help=f"The table starts at the week holding this date and runs to {day:%d %b %Y}. Clear the "
                                   f"box for the usual last {SHOW_WEEKS} weeks. The main trend below does not change "
                                   f"with it. Earliest: {FIRST_WEEK:%d %b %Y}.")
        if since is None:
            c2.caption(f"Pick a date to see every week from then to {day:%d %b %Y} (usual: last {SHOW_WEEKS} weeks).")
        else:
            try:
                with st.spinner("Reading the weeks…"):
                    x = cached_index_weekly(day, sym, lot, latest, weeks_to_read(since, day))
                got = known_weeks(x.get("weeks") or [], since)
            except Exception:                                       # noqa: BLE001 - the usual weeks stand
                got = []
            if got:
                v = {"weeks": got, "days": x["days"]}
                a = x["days"][got[-1]["end"]]["rows"][0]["day"]
                late = _monday(a) > _monday(since)
                c2.caption((f"{name} has no reading before {a:%d %b %Y}." if late else
                            f"From the week holding {since:%a %d %b %Y}.")
                           + f" Clear the box to go back to the last {SHOW_WEEKS} weeks.")
            else:
                c2.markdown(f":orange[⚠ those weeks could not be read: showing the last {SHOW_WEEKS}]")
                since = None
    n = len(v["weeks"])
    many = f"{n} week{'s' if n != 1 else ''}"
    head.markdown(f"#### {name} — week by week, " + (f"last {many}" if since is None else f"since {a:%d %b %Y}, {many}"))
    return v


@st.fragment                    # a tick or a picked date redraws these tables only, not the whole page
def _weeks(sym: str, name: str, v: dict, day, lot, latest) -> None:
    """The weeks; a ticked one opens its days right under its own row, as on Big Players."""
    from src.dashboard.views import sector_stance_board as board
    v = _pick_since(sym, name, v, day, lot, latest)
    rows = week_rows(v["weeks"], v["days"], name)
    ids = [f"{k['end']:%Y%m%d}" for k in v["weeks"]]
    # index and session are in both: an open week never carries over to another index's or date's numbers
    ctx, prefix = (sym, day), f"ip_week_{sym}"
    cur = board._resolve(ids, day, _WEEK, prefix, ctx)
    for i, x in zip(ids, rows):
        x["Week"] = ("▾ " if i == cur else "▸ ") + x["Week"]
    help_ = W_HELP | {name: W_HELP["Index"]}
    chips = ("Futures: what happened", "Options: what happened")
    wide = {"Week": 245, "Day": 245, "Futures: what happened": 195, "Options: what happened": 245, "Open interest change": 150}
    keys = [k for k, _ in board._keys(prefix, day, cur)]
    if cur is None:
        _table(rows, help_, chips, wide, key=keys[0])
        st.caption("☑ Tick a week on the left to see what happened on each day of it.")
        return
    n = ids.index(cur) + 1
    k = v["weeks"][n - 1]
    d = v["days"][k["end"]]
    _table(rows[:n], help_, chips, wide, key=keys[0], tick=n - 1)
    with st.container(border=True):
        # Close sits beside the title: at the far right the table's hover toolbar covers it
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"##### {name} day by day — {week_span(k, d, True)}", width="content")
            st.button("Close", icon=":material/close:", key=f"ip_week_close_{sym}", on_click=board._close,
                      args=(_WEEK, ctx), width="content", help="Fold the days away (or untick the week).")
        days = day_table(d, rows[n - 1], name)
        with st.container(gap=None):                 # a light blue line sets the whole-week row apart from the days
            _table(days, D_HELP | {name: D_HELP["Index"]}, chips, wide)
            st.html(board._lines_above([len(days) - 1], len(days)), unsafe_allow_javascript=True)
        for line in day_text(name, d, k):
            st.markdown(line)
    if n < len(rows):
        _table(rows[n:], help_, chips, wide, key=keys[1])


def render(sym: str, name: str, day, lot, latest, stance: str | None = None) -> None:
    from src.dashboard.cache.queries import cached_index_weekly
    try:
        with st.spinner("Reading the weeks…"):
            v = cached_index_weekly(day, sym, lot, latest, SHOW_WEEKS)
    except Exception as e:                                              # noqa: BLE001 - the rest of the page stands
        st.caption(f":orange[⚠ weekly tables not read ({type(e).__name__}): the other tables stand]")
        return
    if v.get("error") or not v.get("weeks"):
        st.caption(v.get("error") or "Fewer than two weeks on record by this date.")
        return
    _weeks(sym, name, v, day, lot, latest)
    st.markdown("##### Main trend — is the move still being built, or being undone?")
    _table(trend_rows(v), T_HELP, ("Main trend",),
           {"Book": 120, "Main trend": 200, "What made the move": 340, "What is undoing it": 285, "Built": 290, "Now": 175,
            "Weeks since peak": 130})
    st.markdown(sentence(name, v, stance))
    oi = v["weeks"][0]["oi"]
    if lot and oi is not None and oi < THIN:
        st.caption(f":orange[⚠ only {oi:,.0f} futures contracts are open: 'new longs', 'shorts closing' and the like rest on very "
                   "few trades here]")
    st.caption("A description, not a call. Tested 2022–2026 on 4 indices: no week label and no trend stage told where the "
               "index went over the next 1 to 8 weeks. Options are not a second opinion: they sat on the same side as the "
               "index's own move in 96% of the weeks when both took a side." + ("" if lot else " Lot size unknown: positions are in shares."))
