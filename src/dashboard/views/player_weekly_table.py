"""
Week by week, inside the ticked player's panel on Big Players (F&O): is the main position still being
built, or being taken apart? Rules and measured worth: src/analytics/player_weekly.py. This file only draws.
"""
from __future__ import annotations

import importlib
from datetime import date

import pandas as pd
import streamlit as st

from src.analytics import player_legs, player_traded, player_weekly
from src.analytics.expiry_week import week_to

# the running server re-reads src/dashboard only: pull these in again whenever this view reloads, or an
# edit there stays invisible until a restart (27 Dec 2026). All are plain functions and constants, no state.
importlib.reload(player_traded)                 # before player_weekly, which imports from it
player_legs, player_weekly = importlib.reload(player_legs), importlib.reload(player_weekly)
moved = player_legs.moved
SHOW_WEEKS, CHANCE, ODDS_PLAYERS = player_weekly.SHOW_WEEKS, player_weekly.CHANCE, player_weekly.ODDS_PLAYERS
TURN, WEAK, WINDOW = player_weekly.TURN, player_weekly.WEAK, player_weekly.WINDOW

UP, DOWN, SLATE = "#16a34a", "#dc2626", "rgba(148,163,184,0.24)"
# main trend: the colour is the SIDE, its strength is the stage. No amber: next to BUYING it reads as red (user, 27 Dec 2026)
FADE = {"WEAKENING": {"▲": "rgba(22,163,74,0.50)", "▼": "rgba(220,38,38,0.50)"},
        "TURNING": {"▲": "rgba(22,163,74,0.22)", "▼": "rgba(220,38,38,0.22)"}}
SIDE = {"fut": {"up": "BUYING", "down": "SELLING"}, "opt": {"up": "BULLISH", "down": "BEARISH"}}
STAGE = {"building": "STILL BUILDING", "weakening": "WEAKENING", "turning": "TURNING"}
BOOK = {"fut": "Index futures", "opt": "Index options"}

T_HELP = {
    "Book": "Futures = longs minus shorts, in contracts. Options = bullish side (calls bought + puts sold) minus "
            "bearish side, as % of all open index-option contracts: weekly expiry wipes out raw option counts.",
    "Main trend": f"**First word + colour = the side** of the big move in the position. It starts as the biggest "
                  f"move of the last {WINDOW} weeks and changes side only when all of it is undone, or its peak is "
                  f"more than {WINDOW} weeks old. Green ▲ = buying / bullish. Red ▼ = selling / bearish.\n\n"
                  "**Second word = is that move still alive?** The colour fades as it is undone:\n\n"
                  f"- STILL BUILDING (solid): under {WEAK:.0%} undone\n"
                  f"- WEAKENING (dimmer): {WEAK:.0%} to {TURN:.0%} undone\n"
                  f"- TURNING (faintest): {TURN:.0%} or more undone\n\n"
                  "**Example:** ▲ BUYING · WEAKENING = they bought for weeks and have since sold part of it back. "
                  "Most of the buying still stands.\n\n"
                  "It is the direction of the move, not what they hold: a player can be BUYING and still be net "
                  "short (see Now). It is not a Nifty call.",
    "What made the move": "The parts behind the label, from the start to the peak.\n\n"
                          "**Futures, in contracts.** BUYING = longs added (new bullish bets) or shorts closed (old "
                          "bearish bets removed). SELLING = shorts added (new bearish bets) or longs closed (old "
                          "bullish bets removed).\n\n"
                          "**Options, in % of the whole market's open contracts** (the two biggest parts). BULLISH = "
                          "more calls bought, more puts sold, fewer calls sold or fewer puts bought. BEARISH = the "
                          "opposite.\n\nClosed includes contracts that simply expired.",
    "What is undoing it": "The same parts since the peak, going the other way. These are what is weakening the move.",
    "Built": "The net position where the move started and where it peaked, at week ends. If it goes back past the "
             "start, the whole move is undone and the main trend changes side. ≈ = NSE changed the lot size since "
             "the start, so the older number is converted.",
    "Now": "The position at the last session shown.",
    "Given back": "How much of that build has been undone since the peak. 0% = at the peak, 100% = all of it undone.",
    "Weeks since peak": "Weeks since the position was at its most extreme.",
}
W_HELP = {
    "Week": "**A week runs from one Nifty expiry to the next: Wednesday to Tuesday.** Up to 28 Aug 2025 Nifty expired on "
            "Thursdays, so those weeks run Friday to Thursday.\n\n"
            "Shown: first and last trading day, and how many there were. Holidays are left out. 'so far' = the week is "
            "not over: after 2 sessions its label matches the finished week's only about half the time, after 4 "
            "about two times in three (options: more often). "
            "Weeks of an earlier year carry their year. Tick a "
            "week to open its days right under it.",
    "Futures: what they did": "Net change against the usual weekly change of the past year; small = FLAT. New longs / "
                              "new shorts = opening, longs / shorts closing = exiting. In a week that ends with the monthly expiry "
                              "contracts that expired cannot be told from closing, so only the side is given.\n\n"
                              "**EXPIRY, NO SIDE** = the change came only from monthly contracts expiring; on the trading days "
                              "they went the other way. Tick the week to see it.",
    "Longs": "Change in long contracts over the week.",
    "Shorts": "Change in short contracts over the week. Minus = shorts were cut.",
    "Net change": "Longs added minus shorts added = Traded + Expired. Plus = buying, minus = selling. ≈ = NSE changed "
                  "the lot size that week, so it is approximate.",
    "Traded": "Index futures they really bought minus sold that week, from NSE's file of contracts traded.\n\n"
              "**In a monthly expiry week, do not read it as their view:** part of it only replaces contracts that "
              "expired. That is why the label does not follow it.",
    "Expired": "The part of the net change nobody traded: contracts that left by themselves at a monthly expiry. "
               "Plus = more shorts than longs expired, minus = more longs than shorts.\n\n"
               "**Example:** Net change +19,453 = Traded -29,714 + Expired +49,167. It looks like buying, but they sold; "
               "the plus is old shorts expiring.\n\n"
               "'lot size' = NSE changed the lot size. 'NSE files differ' = no expiry, the two files just disagree.",
    "Net position": "Longs minus shorts at the end of the week.",
    "Options": "BULLISH or BEARISH on index options, then the biggest reason for it that week.\n\n"
               "- BULLISH: more calls bought, more puts sold, fewer calls sold, fewer puts bought\n"
               "- BEARISH: more calls sold, more puts bought, fewer calls bought, fewer puts sold\n\n"
               "Contracts really added or cut on the week's trading days, against their usual week. "
               "More / fewer in the reason = than in their average week of the past year (a week not over yet: the biggest part so far). The evenings on "
               "which options expired are left out: positions vanish there without anyone trading.",
    "Nifty": "Nifty's move over the same week. It moves WITH FII positions, not after them.",
}


def _move(x: float) -> str:
    return "0.0%" if abs(x) < 0.05 else f"{x:+.1f}%"


def _lvl(book: str, x: float) -> str:
    return f"{x:+,.0f}" if book == "fut" else f"{x:+.1f}%"


def trend_word(book: str, t: dict) -> str:
    if t["stage"] == "none":
        return "■ NO CLEAR TREND"
    if t["stage"] not in STAGE:
        return "—"
    mark = {"up": "▲", "down": "▼"}[t["side"]]
    return f"{mark} {SIDE[book][t['side']]} · {STAGE[t['stage']]}"


def _part(book: str, x: dict) -> str:
    return f"{x['what']} {x['size']:,.0f}" if book == "fut" else f"{x['what']} {x['size']:.1f}%"


def parts_text(book: str, parts: list[dict], side: str) -> str:
    """The parts that pushed towards `side`; for futures also the part that pulled against it."""
    s = 1 if side == "up" else -1
    show = 0.5 if book == "fut" else 0.05                     # would print as 0
    parts = [x for x in parts if x["size"] >= show]
    out = " · ".join(_part(book, x) for x in [x for x in parts if x["push"] * s > 0][:2]) or "—"
    against = [x for x in parts if x["push"] * s < 0] if book == "fut" and out != "—" else []
    return out + (f" (but {_part(book, against[0])})" if against else "")


D_HELP = {
    "Day": "One row per trading session of the ticked week. The last row is the whole week, as in the table above.",
    "Futures: what they did": "That day's net change against their usual daily change of the past year; small = FLAT. "
                              "On the monthly expiry day contracts drop out by themselves, so no side is given.",
    "Longs": "Change in long contracts that day.",
    "Shorts": "Change in short contracts that day. Minus = shorts were cut.",
    "Net change": "Longs added minus shorts added. The days add up to the whole week. ≈ = NSE changed the lot size.",
    "Traded": "Index futures they really bought minus sold that day. On an expiry day part of it may only replace "
              "contracts that expired.",
    "Expired": "Contracts that left by themselves at an expiry, without a trade. Plus = more shorts than longs expired. "
               "Traded + Expired = Net change.",
    "Net position": "Longs minus shorts at the end of the day.",
    "Options": "Contracts really added or cut on index options that day, against their usual day; then the biggest "
               "reason.\n\n"
               "**EXPIRY DAY** = the day's expiring options left the book (it shrinks by a third or more), which "
               "moves the numbers without anyone trading, so no side is given.\n\n"
               "The whole-week row adds up the days, expiry days left out, and compares the sum with their usual week.",
    "Nifty": "Nifty's move that day.",
}


def _left(r: dict) -> str:
    """The Expired cell: a plain number only when an index expiry explains it."""
    x = r.get("expired")
    if x is None or not r["left"]:
        return "—"
    return f"{x:+,.0f}" + {"lot": " · lot size", "files": " · NSE files differ"}.get(r["left"], "")


def day_table(d: dict, week: dict, small_opt: bool) -> list[dict]:
    """The ticked week's sessions, then `week` = its own row from week_rows as the total."""
    def n(x, lot=""):
        return "—" if x is None else f"{'≈ ' if lot else ''}{x:+,.0f}"
    out = []
    for r in d["rows"]:
        row = dict.fromkeys(D_HELP, "—") | {"Day": f"{r['day']:%a %d %b}",
                                            "Nifty": "—" if r["nifty"] is None else _move(r["nifty"])}
        if not r["file"]:
            row["Futures: what they did"] = "· no NSE file"
        else:
            fut = {"up": "▲ BUYING", "down": "▼ SELLING", "flat": "■ FLAT", "expiry": "· EXPIRY DAY"}.get(r["fut"], "—")
            opt = {"up": "▲ BULLISH", "down": "▼ BEARISH", "flat": "■ FLAT", "expiry": "· EXPIRY DAY"}.get(r["opt"], "—")
            row |= {"Day": row["Day"] + (f" · {r['span']} sessions' change" if r["span"] > 1 else ""),
                    "Futures: what they did": fut + (f" · {r['how']}" if r["how"] else ""),
                    "Longs": n(r["long_chg"], r["lot"]), "Shorts": n(r["short_chg"], r["lot"]),
                    "Net change": n(r["net_chg"], r["lot"]), "Traded": n(r.get("traded"), r["lot"]),
                    "Expired": _left(r), "Net position": n(r["net"]),
                    "Options": "· too small" if small_opt else opt + (f" · {r['why']}" if r["why"] else "")}
        out.append(row)
    total = {c: week[c] for c in D_HELP if c != "Day"}
    return out + [{"Day": "Whole week"} | total]


def day_text(name: str, d: dict, k: dict) -> list[str]:
    """Which day did most of it, and which weekdays had no session."""
    out, net = [], k["net_chg"]
    days = [r for r in d["rows"] if r["file"] and r["net_chg"] is not None]
    if k["fut"] in ("up", "down") and net and len(days) > 1:
        verb = "buying" if net > 0 else "selling"
        top = max(days, key=lambda r: r["net_chg"] * (1 if net > 0 else -1))
        real = [r for r in days if r["fut"] != "expiry"]
        same = sum(r["net_chg"] * net > 0 for r in real)
        head = f"Biggest {verb} day: {top['day']:%a %d %b}" if top["fut"] != "expiry" else \
            f"Biggest change: {top['day']:%a %d %b}, the monthly expiry"
        out.append(f"**{head}**, {top['net_chg']:+,.0f} of the week's {net:+,.0f}"
                   + (". " if top["fut"] != "expiry" else "; part of that is contracts that simply expired. "
                      if top.get("expired") is None else
                      f": {top['traded']:+,.0f} traded and {top['expired']:+,.0f} contracts that simply expired. ")
                   + f"{name} was a net {'buyer' if net > 0 else 'seller'} on {same} of {len(real)} "
                   + ("days" if len(real) == len(days) else "other days")
                   + (", and other days took part of it back." if abs(top["net_chg"]) > abs(net) else "."))
    elif len(days) > 1 and k["fut"] == "flat":
        out.append(f"**A flat week overall:** the days added up to only {net:+,.0f} contracts, small for {name}.")
    for key, word in (("closed", "No trading"), ("to_come", "Still to come")):
        if d[key]:
            out.append(f"{word}: " + ", ".join(f"{x:%a %d %b}" for x in d[key]) + ".")
    return out


def _spans(book: str, t: dict, legs) -> tuple[list, list]:
    """(parts from start to peak, parts from peak to now)"""
    if legs is None or not len(legs) or t["stage"] not in STAGE:
        return [], []
    return moved(legs, book, t["start"], t["peak"]), moved(legs, book, t["peak"], legs.index[-1])


def trend_rows(w: dict, small_opt: bool, legs: dict | None = None) -> list[dict]:
    out = []
    for b in ("fut", "opt"):
        t = w[b]
        row = dict.fromkeys(T_HELP, "—") | {"Book": BOOK[b]}
        if b == "opt" and small_opt:
            row["Main trend"] = "· too small"
        else:
            row["Main trend"] = trend_word(b, t)
            if t["stage"] in STAGE:
                made, undone = _spans(b, t, (legs or {}).get(b))
                other = "down" if t["side"] == "up" else "up"
                row |= {"What made the move": parts_text(b, made, t["side"]),
                        "What is undoing it": parts_text(b, undone, other) if t["back"] >= 0.005 else "—"}
                row |= {"Built": f"{'≈ ' if t.get('lot') else ''}{_lvl(b, t['start_v'])} ({t['start']:%d %b}) → {_lvl(b, t['peak_v'])} ({t['peak']:%d %b})",
                        "Now": _lvl(b, t["now_v"]), "Given back": f"{t['back']:.0%}",
                        "Weeks since peak": str(t["since_peak"])}
        out.append(row)
    return out


def week_span(k: dict, d: dict, year: bool = False) -> str:
    """'14 Dec - 18 Dec | 5 Sessions' (the user's format): the week's first and last trading day, from its own days.
    `year` adds the year of the last day: a long table holds the same dates of several years."""
    held = [r["day"] for r in d["rows"]]
    a, b, n = held[0], held[-1], len(held)
    out = (f"{a:%d %b} - {b:%d %b}" if n > 1 else f"{a:%d %b}") + (f" {b:%Y}" if year else "") + f" | {n} Session{'s' if n != 1 else ''}"
    return (out + (" so far" if k["open"] else "") + (f" · numbers to {k['end']:%d %b}" if b > k["end"] else "")
            + (" · data gap before" if k["gap"] else ""))


def week_rows(weeks: list[dict], days: dict, small_opt: bool) -> list[dict]:
    def n(x, lot=""):
        return "—" if x is None else f"{'≈ ' if lot else ''}{x:+,.0f}"

    out = []
    for k in weeks:
        fut = {"up": "▲ BUYING", "down": "▼ SELLING", "flat": "■ FLAT", "expiry": "· EXPIRY, NO SIDE"}.get(k["fut"], "—")
        fut += f" · {k['how']}" if k["how"] else " · monthly expiry" if k["expiry"] and fut[0] in "▲▼■" else ""
        out.append({
            "Week": week_span(k, days[k["end"]], k["end"].year != weeks[0]["end"].year),
            "Futures: what they did": fut, "Longs": n(k["long_chg"], k["lot"]), "Shorts": n(k["short_chg"], k["lot"]),
            "Net change": n(k["net_chg"], k["lot"]), "Traded": n(k.get("traded"), k["lot"]), "Expired": _left(k),
            "Net position": n(k["net"]),
            "Options": "· too small" if small_opt else
                       {"up": "▲ BULLISH", "down": "▼ BEARISH", "flat": "■ FLAT"}.get(k["opt"], "—") + (f" · {k['why']}" if k["why"] else ""),
            "Nifty": "—" if k["nifty"] is None else _move(k["nifty"])})
    return out


MOSTLY = {"shorts closed": "mostly old short bets being closed, not new long bets",
          "longs added": "mostly new long bets",
          "shorts added": "mostly new short bets",
          "longs closed": "mostly old long bets being closed, not new short bets"}


def _nature(parts: list[dict], side: str) -> str | None:
    """Named only when one part did at least two thirds of the pushing."""
    s = 1 if side == "up" else -1
    push = [x for x in parts if x["push"] * s > 0]
    return MOSTLY[push[0]["what"]] if push and push[0]["size"] >= 2 / 3 * sum(x["size"] for x in push) else None


def _near_cut(back: float) -> str:
    """Said when the stage hangs on a hair: ending the week a day later is enough to change the word."""
    cut = next((x for x in (WEAK, TURN) if abs(back - x) <= 0.03), None)
    if cut is None:
        return ""
    a, b = ("STILL BUILDING", "WEAKENING") if cut == WEAK else ("WEAKENING", "TURNING")
    return f" That is close to the {cut:.0%} line between {a} and {b}: one ordinary day can change the word."


def weekly_text(name: str, w: dict, legs: dict | None = None) -> list[str]:
    """The futures trend in plain words, with how often such a stage went all the way."""
    t = w["fut"]
    if t["stage"] == "no data":
        return ["Not enough weekly history on this date for a main trend."]
    if t["stage"] == "none":
        return [f"**No clear trend:** {name}'s futures position has moved far less than usual lately."]
    did, undo = ("bought", "sold back") if t["side"] == "up" else ("sold", "bought back")
    made, undone = _spans("fut", t, (legs or {}).get("fut"))
    kind = _nature(made, t["side"])
    kind = f" This was {kind}." if kind else ""
    size = f"{abs(t['peak_v'] - t['start_v']):,.0f}"
    out = f"**{name} {did} a net {size} contracts from {t['start']:%d %b} to {t['peak']:%d %b}."
    if t["stage"] == "building":
        tail = "." if t["back"] < 0.005 else f": only {t['back']:.0%} {undo} so far."
        return [out + f"**{kind} That build is still standing{tail}{_near_cut(t['back'])}"]
    back = _nature(undone, "down" if t["side"] == "up" else "up")
    out += f"**{kind} **Since then {t['back']:.0%} has been {undo}**" + (f": {back}." if back else ".") + _near_cut(t["back"])
    k = t.get("odds") if name in ODDS_PLAYERS else None
    if k:
        out += (f" When {name} reached this stage before ({k[0]} finished cases since 2018), the whole move was undone "
                f"{k[1]:.0f}% of the time; otherwise the old trend came back. Chance alone gives about "
                f"{CHANCE[t['stage']]}%.")
    return [out]


def clash_text(normal: str, t: dict) -> str | None:
    """Why the 21-session stance in the table above can say the opposite of the main trend."""
    if t["stage"] not in STAGE or normal not in ("up", "down") or normal == t["side"]:
        return None
    say = SIDE["fut"]
    return (f"**Why {say[t['side']]} here but {say[normal]} in the normal view above?** The normal view is the last month or so "
            f"only. This is the bigger move since {t['start']:%d %b}; the recent {say[normal].lower()} is what "
            "is undoing it.")


def _colour(v: str) -> str:
    for stage, by_side in FADE.items():
        if v.endswith(stage):
            return by_side[v[0]]
    return {"▲": UP, "▼": DOWN, "■": SLATE}.get(v[:1], "rgba(128,128,128,0.10)")


def _table(rows: list[dict], help_: dict, chips: tuple, wide: dict, key: str | None = None, tick: int | None = None,
           spare: int = 3) -> None:
    """Draw the rows. With `key` each row gets a check button; `tick` = the row that starts ticked.
    `spare` = pixels under the last row: 16 leaves room for a sideways scroll bar, 3 leaves no empty strip."""
    df = pd.DataFrame(rows)
    cfg = {c: st.column_config.TextColumn(c, help=help_[c], width=wide.get(c, 105)) for c in df}
    for c in chips:
        vals = list(df[c])
        uniq = list(dict.fromkeys(vals))
        df[c] = [[x] for x in vals]
        cfg[c] = st.column_config.MultiselectColumn(c, help=help_[c], width=wide.get(c, 105), options=uniq,
                                                    color=[_colour(x) for x in uniq])
    pick = {} if key is None else {"key": key, "on_select": "rerun", "selection_mode": "single-row",
                                   "selection_default": None if tick is None else {"selection": {"rows": [tick]}}}
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, height=35 * (len(df) + 1) + spare, **pick)


_WEEK = "bp_open_week"          # ((player, session), week end) of the open week


def _weeks(name: str, w: dict, small: bool, legs: dict, day: date) -> None:
    """The weeks; a ticked one opens its days right under its own row, like the sector and index tables."""
    from src.dashboard.views import sector_stance_board as board
    rows = week_rows(w["weeks"], w["days"], small)
    ids = [f"{k['end']:%Y%m%d}" for k in w["weeks"]]
    # player and session are in both: an open week must never carry over to another player's or date's numbers
    ctx, prefix = (name, day), f"bp_week_{name}"
    cur = board._resolve(ids, day, _WEEK, prefix, ctx)
    chips = ("Futures: what they did", "Options")
    wide = {"Futures: what they did": 205, "Options": 225, "Week": 240, "Day": 210,
            "Longs": 80, "Shorts": 80, "Net change": 95, "Traded": 85, "Net position": 100, "Nifty": 70}    # no sideways scroll
    for i, x in zip(ids, rows):
        x["Week"] = ("▾ " if i == cur else "▸ ") + x["Week"]
    keys = [k for k, _ in board._keys(prefix, day, cur)]
    if cur is None:
        _table(rows, W_HELP, chips, wide, key=keys[0])
        st.caption("☑ Tick a week on the left to see what they did on each day of it.")
        return
    n = ids.index(cur) + 1
    k = w["weeks"][n - 1]
    d = w["days"][k["end"]]
    _table(rows[:n], W_HELP, chips, wide, key=keys[0], tick=n - 1)
    with st.container(border=True):
        # Close sits beside the title: at the far right the table's hover toolbar covers it
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"##### {name} day by day — {week_span(k, d, True)}", width="content")
            st.button("Close", icon=":material/close:", key=f"bp_week_close_{name}", on_click=board._close,
                      args=(_WEEK, ctx), width="content", help="Fold the days away (or untick the week).")
        days = day_table(d, rows[n - 1], small)
        with st.container(gap=None):                 # a light blue line sets the whole-week row apart from the days
            _table(days, D_HELP, chips, wide)
            st.html(board._lines_above([len(days) - 1], len(days)), unsafe_allow_javascript=True)
        for line in day_text(name, d, k):
            st.markdown(line)
    if n < len(rows):
        _table(rows[n:], W_HELP, chips, wide, key=keys[1])


FIRST_WEEK = date(2018, 7, 2)     # NSE's files start in January 2018; the labels need half a year of weeks before them
_SINCE = "bp_week_since"          # the picked date; one box for all players, so changing player keeps the range


def weeks_to_read(since: date, day: date) -> int:
    """Enough expiry weeks to reach `since`, in whole years: moving the date inside a year needs no new read."""
    a, b = week_to([pd.Timestamp(since), pd.Timestamp(day)])
    n = -(-(b - a).days // 7) + 1                               # rounded up: the week of 2 Sep 2025 was a short one
    return -(-n // 52) * 52


def weeks_since(weeks: list[dict], since: date) -> list[dict]:
    """The week holding `since` and every later one."""
    return [k for k in weeks if k["to"] >= since]


def _pick_since(name: str, w: dict, day: date) -> dict:
    """The date box above the weeks. Empty = the usual last SHOW_WEEKS weeks. Returns w with the weeks to show."""
    from src.dashboard.cache.queries import cached_player_weekly
    head = st.empty()
    since = None
    if day > FIRST_WEEK:
        old = st.session_state.get(_SINCE)
        if old is not None and not FIRST_WEEK <= old <= day:        # the page moved to a date before the picked one
            st.session_state[_SINCE] = None
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        since = c1.date_input("Show weeks since", value=None, min_value=FIRST_WEEK, max_value=day, key=_SINCE,
                              format="DD/MM/YYYY",
                              help=f"The table starts at the week holding this date and runs to the latest week. Clear "
                                   f"the box for the usual last {SHOW_WEEKS} weeks. Earliest: {FIRST_WEEK:%d %b %Y}.")
        if since is not None:
            with st.spinner("Reading the weeks…"):
                v = cached_player_weekly(day, weeks_to_read(since, day))
            got = [] if v.get("error") else weeks_since(v[name]["weeks"], since)
            if got:
                w = w | {"weeks": got, "days": v[name]["days"]}
            else:
                c2.markdown(f":orange[⚠ those weeks could not be read: showing the last {SHOW_WEEKS}]")
                since = None
        else:
            c2.caption(f"Pick a date to see every week from then until now (usual: last {SHOW_WEEKS} weeks).")
    n = len(w["weeks"])
    if since is None:
        head.markdown(f"##### Week by week — what they did, last {n} weeks")
    else:
        a = w["days"][w["weeks"][-1]["end"]]["rows"][0]["day"]
        head.markdown(f"##### Week by week — what they did since {a:%d %b %Y}, {n} week{'s' if n != 1 else ''}")
        c2.caption(f"From the week holding {since:%a %d %b %Y}. Clear the box to go back to the last {SHOW_WEEKS} weeks.")
    return w


def render_weekly(r: dict, day: date) -> None:
    """r = the ticked player's row from get_player_stance; day = the session the page reads."""
    from src.dashboard.cache.queries import cached_player_legs, cached_player_weekly
    v = cached_player_weekly(day, SHOW_WEEKS)
    if v.get("error"):
        st.info(v["error"])
        return
    w, small = v[r["name"]], r["opt"]["stance"] == "too small"
    legs = {b: f for (p, b), f in cached_player_legs(day).items() if p == r["name"]}
    if w["weeks"]:                                  # order set by the user: the weeks first, then the main trend
        _weeks(r["name"], _pick_since(r["name"], w, day), small, legs, day)
    st.markdown("##### Main trend — is the position still being built, or being closed?")
    _table(trend_rows(w, small, legs), T_HELP, ("Main trend",),
           {"Main trend": 215, "What made the move": 330, "What is undoing it": 300, "Built": 290,
            "Weeks since peak": 130}, spare=16)
    clash = clash_text(r["fut"]["stance"], w["fut"])
    if clash:
        st.markdown(clash)
    for line in weekly_text(r["name"], w, legs):
        st.markdown(line)
    st.caption("This shows a position being taken apart; it does not time Nifty. Tested 2018–2026: after WEAKENING or "
               "TURNING, Nifty over the next 1 to 8 weeks did about what it does after any week.")
