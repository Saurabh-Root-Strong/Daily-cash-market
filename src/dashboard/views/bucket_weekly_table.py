"""
Index Performance: a bucket's 'Weeks' box, under its row. The last 12 weeks (or since a picked date), one row each with the same columns as
the bucket's own row; a ticked week opens its days. Rules: src/analytics/bucket_weekly.py. This file only draws.

The box itself (_weeks, _days, _since) knows no bucket: it asks a source object, here `Bucket`; Sector Performance's
rows have their own (sector_weekly_table.Sector).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import bucket_weekly as bw
from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import sector_index as si

MOVE = "Price move"
_FIRST = {
    "Week": "**From one Nifty expiry to the next: Wednesday to Tuesday** (Friday to Thursday until August 2025). Shown: first "
            "and last trading day, and how many. 'monthly expiry' = the monthly stock contracts settled in that week. 'so far' = the week is not over.\n\n**Every column but Price move is the reading at the close of the "
            "week's LAST trading day**, exactly as this page showed it that evening. Tick a week to see each day.\n\n"
            "**A description, not a call.** Tested on 234 weeks (2022-26), 4 indices: no side, change of side or week against "
            "the side told how the bucket did over the next 1, 2 or 4 weeks (24 tests, best t 1.2, bar 3). "
            "scripts/study_bucket_weekly.py.",
    "Day": "One row per trading day: what this page showed after that day's close. The last row is the whole week, as in "
           "the table above.",
    MOVE: "How far the bucket's near-month stock futures moved in that time, by the bucket's own average (the one its "
          "stance is read from). Each contract against its own last close, so a roll is never a move.",
}


def helps(first: str, sym: str = "NIFTY", split: str = "size") -> dict:
    """The bucket table's own hover texts, for the columns shown here."""
    from src.dashboard.views import index_performance as ip
    keep = ("Near futures | options", "Near held for | pressure", "Next futures | options", "Next held for | pressure", ip.DLV,
            "Stocks (near)", "Since the flip")
    src = ip._OWN_HELP if split == "owner" else ip._SEC_BHELP if si.is_sector(sym) else ip._HELP
    return {first: _FIRST[first], MOVE: _FIRST[MOVE]} | {c: src[c] for c in keep}


def cells(read: dict, days: list, bucket: str, pos: dict | None, dlv: dict | None) -> pd.DataFrame:
    """One row per day, made by the bucket table's own cell builders. `pos` None = options not read yet."""
    from src.dashboard.views import index_performance as ip
    base = dict.fromkeys(("stance", "flip"), None) | {"press_word": "—", "censored": False} | dict.fromkeys(
        ("sessions", "pressure", "since", "worked", "n_long", "n_short", "n_flat", "n_none", "members", "turn_cr"), np.nan)
    out = []
    for d in days:
        r = read.get(d) or {}
        flat = {f"{s}_{k}": v for s in xs.SLOTS for k, v in (base | (r.get(s) or {})).items()}
        c = ip._bucket_cells(next(pd.DataFrame([{"bucket": bucket} | flat]).itertuples()))
        for s in xs.SLOTS:
            exp = (r.get(s) or {}).get("expiry")
            word = "…" if pos is None else ip._bucket_opt_label(pos.get(d) or {"_day": d}, r.get("members") or (), exp,
                                                                r.get("weights"))
            c[f"{s.capitalize()} futures | options"] = ip._fo_tags(c.pop(f"{s.capitalize()} stance"), word)
        c[ip.DLV] = ip._next_cell((dlv or {}).get(d))
        out.append(c)
    return pd.DataFrame(out)


def _near(r: dict | None) -> str | None:
    return ((r or {}).get("near") or {}).get("stance")


def turns(read: dict, days: list, side=_near, who: str = "Near futures") -> str:
    """'Near futures: FLAT to Wed 23 Dec, SHORT from Thu 24 Dec.' A week's row shows only its last day."""
    got = [(d, side(read.get(d))) for d in days]
    got = [(d, s) for d, s in got if s in ("long", "short", "flat")]
    runs: list = []
    for d, s in got:
        if runs and runs[-1][0] == s:
            runs[-1][2] = d
        else:
            runs.append([s, d, d])
    if not runs:
        return ""
    if len(runs) == 1:
        every = "every day" if len(got) == len(days) else f"all {len(got)} days that could be read"
        return f"{who} read {fs.STANCE_CHIP[runs[0][0]]} on {every}." if len(got) > 1 else ""
    show = lambda a, b: f"{a:%a %d %b}" if a == b else f"{a:%a %d} – {b:%a %d %b}"                 # noqa: E731
    return f"**{who} changed side:** " + " → ".join(f"{fs.STANCE_CHIP[s]} {show(a, b)}" for s, a, b in runs) + "."


def basket_notes(read: dict, weeks: list, sym: str = "NIFTY") -> list:
    """A reading uses the members of its own day: say when the bucket held other stocks than today."""
    old = {k["end"] for k in weeks if k["end"] < xs.BASE_FROM}
    if si.is_sector(sym):
        old = {k["end"] for k in weeks if xs.basket(k["end"], sym).get("backfilled")}
    out, now = [], set((read.get(weeks[0]["end"]) or {}).get("members") or ())
    for k in weeks[1:]:
        then = set((read.get(k["end"]) or {}).get("members") or ())
        if k["end"] not in old and then and then != now:
            a, b = sorted(now - then), sorted(then - now)
            show = lambda x: ", ".join(x[:6]) + (f" and {len(x) - 6} more" if len(x) > 6 else "")       # noqa: E731
            out.append(f"weeks up to {k['end']:%d %b %Y} used the bucket's members of that time"
                       + (f"; since joined: {show(a)}" if a else "") + (f"; since left: {show(b)}" if b else ""))
            break
    if old:
        out.append(f"weeks up to {max(old):%d %b %Y} use a later list of members (none was saved for those dates): some of "
                   "these stocks were not in the bucket then, and today's leaders are the ones that rose")
    return out


def _options(sym: str, bucket: str, split: str, days: tuple, latest: date, bar=None) -> tuple:
    """({day: positions}, error or None). Read by size bucket, so All and the owner groups reuse the same reads."""
    from src.dashboard.cache.queries import cached_bucket_positions
    parts: dict = {}                                    # fixed 13-week blocks: a new start date re-reads one block, not all
    for d in days:
        parts.setdefault(d.toordinal() // 91, []).append(d)
    size = dict.fromkeys(bw.kind(b) for d in days for b in (xs.basket(d, sym).get("buckets") or {}))
    if split == "size" and bw.kind(bucket) != "All":
        size = [bw.kind(bucket)]
    elif len(size) > 1:
        size = [b for b in size if b != "All"]
    out = {d: {"_day": d} for d in days}
    try:
        for i, (b, part) in enumerate(jobs := [(b, tuple(p)) for p in parts.values() for b in size]):
            if bar is not None and len(jobs) > 6:
                bar.progress(i / len(jobs), f"Reading the options of {len(days)} weeks, newest first…")
            for d, r in cached_bucket_positions(part, latest, sym, b).items():
                out[d] |= r
    except Exception as e:                                              # noqa: BLE001 - the futures columns stand
        return {d: {"_day": d, "_err": type(e).__name__} for d in days}, f"options not read ({type(e).__name__})"
    return out, None


def _delivery(read: dict, days: tuple) -> tuple:
    from src.dashboard.cache.queries import cached_delivery_days, cached_sector_stance_latest
    try:
        latest = cached_sector_stance_latest()
        lists = tuple((d, tuple((read[d]["weights"] or dict.fromkeys(read[d]["members"], 1.0)).items()))
                      for d in days if (read.get(d) or {}).get("members"))
        return (cached_delivery_days(latest, lists) if latest and lists else {}), None
    except Exception as e:                                              # noqa: BLE001
        return {}, f"delivery stance not read ({type(e).__name__})"


def _rows(names: list, first: str, rets: list, c: pd.DataFrame) -> pd.DataFrame:
    c = c.assign(**{first: names, MOVE: [np.nan if x is None or not np.isfinite(x) else round(100 * x, 1) + 0.0
                                            for x in rets]})
    return c[list(helps(first))]


def _filled(slot, key: str, draw, load) -> None:
    """The futures columns at once, the slow options and delivery when read. Seen before = straight from the cache."""
    if not st.session_state.get(key):
        with slot.container():
            draw(None, False)
    bar = st.empty()
    with st.spinner("Reading the options and delivery of these days…"):
        slow, notes = load(bar)
    bar.empty()
    with slot.container():
        draw(slow, True)
    st.session_state[key] = True
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))


def known(v: dict, since: date, side=_near) -> dict:
    """`v` from the week holding `since`, without the oldest weeks that have no side yet."""
    got = [k for k in v["weeks"] if k["to"] >= since]
    while got and side(v["read"].get(got[-1]["end"])) in (None, "no data"):
        got.pop()
    return v | {"weeks": got}


class Bucket:
    """What the box needs to know about one index bucket."""
    who, side = "Near futures", staticmethod(_near)

    def __init__(self, sym: str, bucket: str, day: date, latest: date, split: str):
        from src.dashboard.views.index_weekly_table import FIRST_WEEK
        self.sym, self.name, self.day, self.latest, self.split = sym, bucket, day, latest, split
        self.tag, self.since_key, self.first = f"ip_{sym}_{split}_{bucket}", f"ip_bw_since_{split}", FIRST_WEEK

    def weekly(self, n: int, bar=None) -> dict:
        from src.dashboard.cache.queries import cached_bucket_weekly
        return cached_bucket_weekly(self.day, self.latest, self.sym, self.name, self.split, n)

    def readings(self, days: tuple) -> dict:
        from src.dashboard.cache.queries import cached_bucket_readings
        return cached_bucket_readings(days, self.latest, self.sym, self.name, self.split)

    def load(self, read: dict, days: tuple, bar=None) -> tuple:
        """(the slow columns' readings, notes)."""
        pos, a = _options(self.sym, self.name, self.split, days, self.latest, bar)
        dlv, b = _delivery(read, days)
        return (pos, dlv), [x for x in (a, b) if x]

    def rows(self, names: list, first: str, rets: list, read: dict, days: list, slow: tuple | None) -> pd.DataFrame:
        return _rows(names, first, rets, cells(read, days, self.name, *(slow or (None, None))))

    def helps(self, first: str) -> dict:
        return helps(first, self.sym, self.split)

    def draw(self, *a, **k):
        from src.dashboard.views import index_performance as ip
        return ip._draw(*a, **k)

    def tagged(self, c: str) -> bool:
        from src.dashboard.views import index_performance as ip
        return c == ip.DLV or c.endswith("futures | options")

    def notes(self, read: dict, weeks: list) -> list:
        return basket_notes(read, weeks, self.sym)


def _since(src, v: dict, head) -> tuple:
    """The date box, as on the index's own weekly table. Empty = the usual last weeks. (weeks to show, picked date or None)"""
    from src.dashboard.views.player_weekly_table import weeks_to_read
    since, a, usual, day, first = None, None, f"last {bw.SHOW_WEEKS} weeks", src.day, src.first
    if day > first:
        key = src.since_key                              # one per table: another row keeps the range
        old = st.session_state.get(key)
        if old is not None and not first <= old <= day:                 # the page moved to a date before the picked one
            st.session_state[key] = None
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        since = c1.date_input("Show weeks since", value=None, min_value=first, max_value=day, key=key, format="DD/MM/YYYY",
                              help=f"The table starts at the week holding this date and runs to {day:%d %b %Y}. Clear the box for "
                                   f"the usual {usual}. Earliest: {first:%d %b %Y}. A long range takes longer the first "
                                   "time: every stock's options are read for every week.")
        if since is None:
            c2.caption(f"Pick a date to see every week from then to {day:%d %b %Y} (usual: {usual}).")
        else:
            bar = st.empty()
            try:
                with st.spinner("Reading the weeks…"):
                    x = known(src.weekly(weeks_to_read(since - timedelta(days=7), day), bar), since, src.side)
            except Exception:                                       # noqa: BLE001 - the usual weeks stand
                x = {"weeks": []}
            bar.empty()
            if x["weeks"]:
                v, a = x, x["weeks"][-1]["days"][0]
                late = x["weeks"][-1]["from"] > since
                c2.caption((f"{src.name} has no reading before {a:%d %b %Y}." if late else
                            f"From the week holding {since:%a %d %b %Y}.") + f" Clear the box to go back to the {usual}.")
            else:
                since = None
                c2.markdown(f":orange[⚠ those weeks could not be read: showing the {usual}]")
    n = len(v["weeks"])
    many = f"{n} week{'s' if n != 1 else ''}"
    head.markdown(f"**{src.name} — week by week**, " + (f"last {many}" if since is None else f"since {a:%d %b %Y}, {many}")
                  + f" · to {v['weeks'][0]['end']:%d %b %Y}")
    return v, since


@st.fragment                    # a ticked week or a picked date redraws this box only, not the whole page
def _weeks(src, v: dict, close: tuple) -> None:
    from src.dashboard.views import index_performance as ip
    from src.dashboard.views.player_weekly_table import week_span
    # Close sits beside the title: at the far right the table's hover toolbar covers it
    with st.container(horizontal=True, vertical_alignment="center"):
        head = st.empty()
        st.button("Close", key=f"bw_close_{src.tag}", icon=":material/close:", width="content",
                  on_click=_shut, args=close)
    v, since = _since(src, v, head)
    if st.session_state.pop(_SHUT, None):               # the row above it is outside this fragment
        st.rerun()
    weeks, read = v["weeks"], v["read"]
    ends = tuple(k["end"] for k in weeks)
    ids = [f"{d:%Y%m%d}" for d in ends]
    tag = f"{src.tag}_{src.day:%Y%m%d}"
    state, prefix = f"bweek_{tag}", f"bw_{tag}" + (f"_{len(weeks)}" if since else "")
    names = [week_span(k, {"rows": [{"day": d} for d in k["days"]]}, k["end"].year != weeks[0]["end"].year)
             + (" · monthly expiry" if k["expiry"] else "") for k in weeks]
    pick = ip._resolve(ids, state, prefix)

    def draw(slow, live) -> None:
        rows = src.rows(names, "Week", [k["ret"] for k in weeks], read, list(ends), slow)
        if not live:
            src.draw(rows, src.helps("Week"), "", spare=16)
            return
        if pick:
            i = ids.index(pick)
            for c in [c for c in rows if src.tagged(c)]:
                rows.at[i, c] = ip._ticked(rows.at[i, c])
        ip._split(rows, ids, pick, prefix, src.helps("Week"),
                  lambda i: _days(src, v, ids.index(i), rows.loc[[ids.index(i)]], names[ids.index(i)], state), spare=16,
                  draw=src.draw)
    _filled(st.empty(), f"{prefix}_seen", draw, lambda bar: src.load(read, ends, bar))
    if pick is None:
        st.caption("☑ Tick a week on the left to see each day of it. Each row = what this page showed after that week's last "
                   "close; only Price move covers the whole week.")
    for x in src.notes(read, weeks):
        st.caption(f":orange[⚠ {x}]")


_SHUT = "bw_shut"


def _shut(fold, args: tuple) -> None:
    fold(*args)
    st.session_state[_SHUT] = True


def _fold(state: str) -> None:
    st.session_state[state] = None


def _days(src, v: dict, n: int, week: pd.DataFrame, name: str, state: str) -> None:
    from src.dashboard.views import sector_stance_board as board
    k = v["weeks"][n]
    days = tuple(k["days"])
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"##### {src.name} day by day — {name}", width="content")
            st.button("Close", icon=":material/close:", key=f"{state}_close", on_click=_fold, args=(state,), width="content",
                      help="Fold the days away (or untick the week).")
        read = src.readings(days)

        def draw(slow, live) -> None:
            rows = src.rows([f"{d:%a %d %b}" for d in days], "Day", [v["ret"].get(d) for d in days], read, list(days), slow)
            whole = week.rename(columns={"Week": "Day"}).assign(Day="Whole week")
            for c in [c for c in whole if src.tagged(c)]:                                         # not a ticked row here
                whole[c] = [["SEP" if x == "SEPH" else f"P{x[1:]}" if x[:1] == "H" else x for x in cell] for cell in whole[c]]
            whole = whole.assign(**{c: "" for c in rows if c not in whole})        # a column of single days only
            rows = pd.concat([rows, whole], ignore_index=True)
            with st.container(gap=None):             # a light blue line sets the whole-week row apart from the days
                src.draw(rows, src.helps("Day"), "")
                st.html(board._lines_above([len(rows) - 1], len(rows)), unsafe_allow_javascript=True)
        _filled(st.empty(), f"{state}_{k['end']:%Y%m%d}_seen", draw, lambda bar: src.load(read, days))
        for x in (turns(read, list(days), src.side, src.who),
                  *(f"{w}: " + ", ".join(f"{d:%a %d %b}" for d in k[c]) + "."
                    for c, w in (("closed", "No trading"), ("to_come", "Still to come")) if k[c])):
            if x:
                st.markdown(x)


def show(src, close: tuple) -> None:
    """`close` = (callback, its arguments) that folds this box."""
    with st.container(border=True):
        try:
            with st.spinner("Reading the weeks…"):
                v = src.weekly(bw.SHOW_WEEKS)
        except Exception as e:                                          # noqa: BLE001 - the rest of the page stands
            st.caption(f":orange[⚠ weekly table not read ({type(e).__name__}): the other tables stand]")
            return
        if not v["weeks"]:
            st.caption("No weeks on record by this date.")
            return
        _weeks(src, v, close)


def render(sym: str, bucket: str, day: date, latest: date, split: str, close: tuple) -> None:
    show(Bucket(sym, bucket, day, latest, split), close)
