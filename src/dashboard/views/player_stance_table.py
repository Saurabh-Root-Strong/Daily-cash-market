"""
Player by player — the first thing on Big Players (F&O): one row each for FII, Pro, Client and DII,
in the style of the futures month-by-month table. Method and measured worth: src/analytics/player_stance.py.
"""
from __future__ import annotations

import importlib
from datetime import date

import pandas as pd
import streamlit as st

from src.analytics import big_players, player_replay, player_stance, positioning_cycle

# the running server re-reads src/dashboard only: pull these in again, in the order they build on each other, or an
# edit there stays invisible until a restart. Functions, constants and re-readable caches only.
for _m in (positioning_cycle, big_players, player_stance, player_replay):
    importlib.reload(_m)
RECENT_N, STUDY, TREND_N = player_stance.RECENT_N, player_stance.STUDY, player_stance.TREND_N

NAMES = {"FII": "FII · foreign institutions", "Pro": "Pro · proprietary desks",
         "Client": "Client · retail + HNI", "DII": "DII · domestic institutions"}
UP, DOWN, SLATE, FAINT = "#16a34a", "#dc2626", "rgba(148,163,184,0.24)", "rgba(128,128,128,0.10)"
FUT = {"up": "▲ BUYING", "down": "▼ SELLING", "flat": "■ FLAT"}
OPT = {"up": "▲ BULLISH", "down": "▼ BEARISH", "flat": "■ FLAT", "too small": "· too small"}
FUT_HP, OPT_HP = "Futures stance held for | pressure", "Options stance held for | pressure"

_PRESS = ("**Left of | :** sessions this label has stood, and the day it appeared ('>' = older than the record).\n\n"
          "**Right of | (pressure):** the chance the SAME label still stands 10 sessions from now. Under 50% = more "
          "likely to change than to last. It is how long the label lasts, NOT how far Nifty goes. ")
HELP = {
    "Player": "The four groups NSE reports. HNI = High Net-worth Individuals. Every contract has two sides, so the "
              "four can never all be buyers: when FII sells, someone here bought.",
    "Futures stance": "Change over about 21 sessions in their net futures as a share of ALL open index futures, "
                      "against the usual size of that change over the past year. Small changes = FLAT. The window "
                      "always holds exactly one monthly expiry, so it runs a few sessions longer or shorter in some "
                      "months. If the contracts really added or cut, or what they did on the trading days, point the "
                      "other way, it reads FLAT.",
    FUT_HP: _PRESS + f"Tested year by year on data it had not seen: AUC {STUDY['auc']['fut']:.2f} "
                     "(0.5 = coin flip, 1 = perfect).",
    "Options stance": "The same rule on index options. Bullish side = calls bought + puts sold; bearish side = calls "
                      "sold + puts bought. Read on 5-session sums, so weekly expiry does not flip it. 'too small' = "
                      "under 2% of the market's option contracts (DII's small standing hedge).",
    OPT_HP: _PRESS + f"Weaker than futures: AUC {STUDY['auc']['opt']:.2f} (0.5 = coin flip, 1 = perfect).",
    "Last 5 sessions": "The same reading over 5 sessions only: what they did most recently. If it points against the "
                       "stance, the stance is being undone. New longs / new shorts = opening; longs / shorts closing "
                       "= exiting.",
    "Holding now": "What they hold tonight, not what they are changing. Futures: longs minus shorts in contracts, and "
                   "the share of their own futures that are longs. Options: which side is bigger, bullish (calls "
                   "bought + puts sold) or bearish (calls sold + puts bought).",
}
_W = {"Player": 180, "Holding now": 370, "Futures stance": 110, FUT_HP: 215,
      "Options stance": 110, OPT_HP: 215, "Last 5 sessions": 290}


def _held(b: dict) -> str:
    if b["stance"] in ("no data", "too small"):
        return "—"
    n = b["sessions"]
    out = f"{'>' if b['censored'] else ''}{n} session{'s' if n != 1 else ''} · since {b['since']:%d %b}"
    return out + (f" | {b['pressure']:.0%}" if b["pressure"] is not None else "")


def _recent(r: dict) -> str:
    f, o = r["fut"], r["opt"]
    if f["recent"] == "no data":
        return "—"
    out = "futures " + {"up": "▲ ", "down": "▼ ", "flat": "■ flat"}[f["recent"]]
    if f["recent"] != "flat":
        out += f["how"] or {"up": "buying", "down": "selling"}[f["recent"]]
    if o["recent"] in OPT and o["recent"] != "too small":
        out += " · options " + OPT[o["recent"]].lower()
    return out


def table_rows(v: dict) -> list[dict]:
    out = []
    for r in v["rows"]:
        f, o = r["fut"], r["opt"]
        net = f["net"]
        hold = "—" if net is None or r["fut_long_pct"] is None else (
            f"futures net {'long' if net > 0 else 'short' if net < 0 else 'zero'} {abs(net):,.0f} "
            f"({r['fut_long_pct']:.0f}% long)")
        if hold != "—" and o["stance"] != "too small" and o["net"]:
            hold += f" · options {'bullish' if o['net'] > 0 else 'bearish'} side"
        out.append({
            "Player": NAMES[r["name"]],
            "Futures stance": FUT.get(f["stance"], "—"), FUT_HP: _held(f),
            "Options stance": OPT.get(o["stance"], "—"), OPT_HP: _held(o),
            "Last 5 sessions": _recent(r), "Holding now": hold})
    return out


def _colour(v: str) -> str:
    return UP if v.startswith("▲") else DOWN if v.startswith("▼") else SLATE if v.startswith("■") else FAINT


def tile_words(r: dict) -> dict:
    """The words a player's tile shows, from the SAME row the table prints, so the two cannot disagree."""
    f, o = r["fut"], r["opt"]
    five = None
    if f["recent"] in FUT:
        five = "FLAT" if f["recent"] == "flat" else (f["how"] or {"up": "buying", "down": "selling"}[f["recent"]]).upper()
    if o["stance"] == "too small":
        opt = "Options: too small to read"
    elif o["stance"] in OPT and o["recent"] in OPT:
        opt = f"Options: {OPT[o['stance']]} · last 5 sessions {OPT[o['recent']].lower()}"
    else:
        opt = None
    side = o["stance"] if o["stance"] in ("up", "down") else o["recent"]
    return {"five": five, "five_side": f["recent"], "opt": opt, "opt_side": side}


_D_PRESS = ("**Left of | :** sessions this label has shown, and since when.\n\n**Right of | (pressure):** the chance the "
            "SAME label still shows later: **2 sessions** on for the next 1–2 days row, **10 sessions** on for the "
            "normal view. How long the read lasts, NOT where Nifty goes. The 2-session number leans on "
            "arithmetic: the two oldest of the 5 days drop out next, so a read built on old days fades. ")
D_HELP = {
    "Read": "**next 1–2 days** = what they did over the last 5 sessions. **normal view** = the same rule over "
            "about 21 sessions (always one monthly expiry inside); options always use 21; it equals this player's row in the table above.",
    "Futures stance": "Same rule as the table above, over the sessions named in the first column. New longs / new "
                      "shorts = opening; longs / shorts closing = exiting (not named when a monthly expiry falls in "
                      "the 5 sessions).",
    FUT_HP: _D_PRESS + f"Futures AUC: {STUDY['short_auc']['fut']:.2f} for 2 sessions, {STUDY['auc']['fut']:.2f} for 10 "
                       "(0.5 = coin flip, 1 = perfect).",
    "Options stance": HELP["Options stance"],
    OPT_HP: _D_PRESS + f"Options AUC: {STUDY['short_auc']['opt']:.2f} for 2 sessions, {STUDY['auc']['opt']:.2f} for 10 "
                       "(0.5 = coin flip, 1 = perfect).",
    "Net futures change": "Longs added minus shorts added over those sessions, in contracts of that day's lot "
                          "size. ≈ = NSE changed the lot size in between, so older counts are converted and "
                          "approximate. The stance itself is a share of the market, so a lot change does not move it.",
}
_D_W = {**_W, "Read": 225, "Futures stance": 190, "Net futures change": 170}


def detail_rows(r: dict) -> list[dict]:
    """The ticked player: the short read, then the normal view (identical to its row above)."""
    f, o = r["fut"], r["opt"]
    sf, so = f["short"], o["short"]
    how = f" · {f['how']}" if f["how"] and sf["stance"] in ("up", "down") else ""

    def chg(n):
        c, lot = r["net_chg"].get(n), r.get("net_lot", {}).get(n)
        return "—" if c is None else f"{'≈ ' if lot else ''}{c:+,.0f} contracts"
    return [
        {"Read": "next 1–2 days · last 5 sessions",
         "Futures stance": FUT.get(sf["stance"], "—") + how, FUT_HP: _held(sf),
         "Options stance": OPT.get(so["stance"], "—"), OPT_HP: _held(so), "Net futures change": chg(RECENT_N)},
        {"Read": f"normal view · last {r.get('trend_n', TREND_N)} sessions",
         "Futures stance": FUT.get(f["stance"], "—"), FUT_HP: _held(f),
         "Options stance": OPT.get(o["stance"], "—"), OPT_HP: _held(o), "Net futures change": chg(TREND_N)}]


def _agree(who: str, book: str, words: dict, short: str, normal: str) -> str | None:
    """One book, last 5 sessions against the normal view. Each book on its own: until 31 Dec 2026 both were merged, and
    futures FLAT / SELLING with options BEARISH twice read "both reads point the same way"."""
    name = {"fut": "Futures", "opt": "Options"}[book]
    if "too small" in (short, normal):
        return None
    if not {short, normal} <= {"up", "down", "flat"}:
        return f"**{name}:** not enough complete history on this date to compare the two reads."
    s, n = (words[x].split(" ", 1)[-1] for x in (short, normal))
    if short == normal:
        return f"**{name}: no side in either read.**" if short == "flat" else f"**{name}: both reads say {n}.**"
    if normal == "flat":
        return f"**{name}:** {s} over the last 5 sessions, but not enough to give the normal view a side."
    if short == "flat":
        return f"**{name}:** {n} in the normal view, but nothing clear in the last 5 sessions."
    return f"**{name}: the last 5 sessions go against the normal view:** {s} now, {n} over the longer time, so {who} is undoing part of it."


def detail_text(r: dict) -> list[str]:
    """Plain words under the detail: do the two reads agree, and what Nifty did after this one before."""
    out = [_agree(r["name"], b, words, r[b]["short"]["stance"], r[b]["stance"])
           for b, words in (("fut", FUT), ("opt", OPT))]
    out, who = [x for x in out if x], r["name"]
    k = r.get("nifty")
    if k and r["fut"]["short"]["stance"] in FUT:
        did = {"up": "buying", "down": "selling", "flat": "flat"}[r["fut"]["short"]["stance"]]
        out.append(
            f"**Nifty after this before:** when {who} futures were {did} over 5 sessions ({k['spells']} separate times "
            f"since 2018), Nifty rose over the next 2 sessions {k['up']:.0f}% of the time, against {k['base']:.0f}% on "
            "any day — " + ("a gap larger than chance usually gives, but one of many checked, so not proof."
                            if k["real"] else "no real difference, so do not trade the next 1–2 days on this alone."))
    return out


def _chips(df: pd.DataFrame, cfg: dict, cols: tuple, help_: dict, width: dict) -> None:
    """Turn the stance columns into coloured blocks, in place."""
    for c in cols:
        vals = list(df[c])
        uniq = list(dict.fromkeys(vals))
        df[c] = [[x] for x in vals]
        cfg[c] = st.column_config.MultiselectColumn(c, help=help_[c], width=width[c], options=uniq,
                                                    color=[_colour(x) for x in uniq])


def _height(n: int) -> int:
    """Header + n rows + room for the sideways scrollbar, which otherwise covers the last row."""
    return 35 * (n + 1) + 16


def _render_detail(r: dict, v: dict) -> None:
    with st.container(border=True):
        st.markdown(f"#### {NAMES[r['name']]} — next 1–2 days and normal view")
        st.markdown(f"**After the close of {v['data_date']:%d %b %Y}** · index futures and index options")
        df = pd.DataFrame(detail_rows(r))
        cfg = {c: st.column_config.TextColumn(c, help=D_HELP[c], width=_D_W[c]) for c in df}
        _chips(df, cfg, ("Futures stance", "Options stance"), D_HELP, _D_W)
        st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, height=_height(len(df)))
        for line in detail_text(r):
            st.markdown(line)
        from src.dashboard.views.player_weekly_table import render_weekly
        render_weekly(r, v["data_date"])


def render_player_stance(selected_date: date) -> dict | None:
    """Draw the table; returns its data for the tiles below (None when there is none)."""
    from src.dashboard.cache.queries import cached_player_stance
    v = cached_player_stance(selected_date)
    if v.get("error"):
        st.info(v["error"])
        return None
    st.markdown("#### Player by player — who is on which side")
    st.markdown(f"**Trend stance** · index futures and index options after the close of {v['data_date']:%d %b %Y}")
    df = pd.DataFrame(table_rows(v))
    cfg = {c: st.column_config.TextColumn(c, help=HELP[c], width=_W[c]) for c in df}
    _chips(df, cfg, ("Futures stance", "Options stance"), HELP, _W)
    ev = st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, key="bp_player_tick", height=_height(len(df)),
                      on_select="rerun", selection_mode="single-row")
    picked = [i for i in ev.selection.rows if i < len(v["rows"])]
    if picked:
        _render_detail(v["rows"][picked[0]], v)
    else:
        st.caption("☑ Tick a player on the left to see their next 1–2 days and normal view.")
    notes = []
    if not v["complete"]:
        notes.append("NSE's file for this session is incomplete or does not balance: the affected columns show —")
    elif all(r["fut"]["stance"] == "no data" for r in v["rows"]):
        notes.append("not enough history before this date for a stance")
    if v["expiry5"]:
        notes.append("monthly expiry fell in the last 5 sessions: contracts that simply expired cannot be told from "
                     "closing, so the last-5 column gives the side only")
    if notes:
        st.markdown(" · ".join(f":orange[⚠ {x}]" for x in notes))
    with st.expander("How to read this table", icon=":material/info:"):
        st.caption(
            f"**It shows who is on which side, not where Nifty goes next.** Tested on 2018–2026: across "
            f"{STUDY['direction_tests']} checks (each player, futures and options, next 1 to 10 sessions) no stance "
            f"called Nifty reliably; FII's side was right {STUDY['fii_hit_10']['fut']}–{STUDY['fii_hit_10']['opt']}% of "
            "the time over 10 sessions, about what Nifty's usual upward drift gives. FII positions move together with "
            "Nifty, not before it. DII futures are mostly a hedge on shares they own, and Pro desks hedge option books, "
            "so their side is not always an opinion. "
            "Hover a column title for its definition.")
    return v
