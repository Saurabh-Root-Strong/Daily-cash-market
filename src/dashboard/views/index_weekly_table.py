"""
Index Performance: week by week, then the main trend, under the index's month-by-month table. The index twin of
the Big Players tables (player_weekly_table.py: same chips, colours, stages). Rules: src/analytics/index_weekly.py.
This file only draws.
"""
from __future__ import annotations

import html
import importlib
import json
import math
from datetime import date, timedelta

import streamlit as st

from src.analytics import index_weekly
from src.analytics.options_stance import FLOW_CUT
from src.analytics.player_weekly import QUIET, TURN, WEAK, WINDOW
from src.dashboard.views.player_weekly_table import STAGE, _move, _table, week_span, weeks_to_read

index_weekly = importlib.reload(index_weekly)      # the running server re-reads src/dashboard only (see player_weekly_table)

SHOW_WEEKS = index_weekly.SHOW_WEEKS
SIDE = {"fut": {"up": "▲ LONG", "down": "▼ SHORT"}, "opt": {"up": "▲ BULLISH", "down": "▼ BEARISH"}}
# scripts/study_index_weekly.py, 4 indices, 2022 - 24 Dec 2026: {(book, stage): (swings, % undone in full, % by chance)}
STUDY = {("fut", "weakening"): (73, 32, 30), ("fut", "turning"): (39, 59, 58)}
STUDY_END = date(2026, 12, 24)

THIN = 1000                 # futures contracts, all months
SAME = 0.02                 # open interest this close to its usual level is called the same (a word only, no label uses it)
WEEK = "Week (Wed–Tue) expiry-wise"      # the user's words, 1 Jan 2027. The hover cards find the column by its first word
W_HELP = {
    WEEK: "**From one Nifty expiry to the next: Wednesday to Tuesday** (Friday to Thursday until August 2025, when Nifty "
            "expired on Thursdays). A holiday on the expiry day moves the expiry to the day before.\n\n"
            "Shown: first and last trading day, and how many there were. Tick a week to open its days right "
            "under it. 'monthly' = the monthly expiry: the monthly contract settled at its end. 'so far' = the week is not over: after 3 sessions the side "
            "matched the final one only 68% of the time.",
    "Futures: what happened": "**Side** = the index's move that week against its usual weekly move of the past year: "
                              "▲ LONG, ▼ SHORT, small = ■ FLAT.\n\n"
                              "**Second part = who was behind it**, from open interest (all months):\n\n"
                              "- new longs: up, positions opened\n- shorts closing: up, positions closed\n"
                              "- new shorts: down, positions opened\n- longs closing: down, positions closed\n\n"
                              "Opened / closed = open interest changed by over 3%. In the week of a monthly expiry it drops anyway and in "
                              "the week after it usually rises, so there it must beat the usual change by over "
                              f"{index_weekly.ROLL_DEAD:.0%}. Nothing after the side = no clear answer.\n\n"
                              "Every contract has a buyer and a seller, so this is the usual reading of price and open "
                              "interest together, not a count of buyers.",
    "Open interest change": "Futures contracts open at the end of the week minus the week before, all months together, "
                            "in today's lot size. The monthly contract drops out at its expiry close, so that week it mostly falls.\n\n"
                            "Point at a number for each month's change.",
    "Usual change": "**How much open interest normally changes in such a week**, from the last 12 monthly expiries. Then "
                    "whether this week's change was higher or lower than that.\n\n"
                    "**Example:** Open interest change -20,000, usual -35,000 · higher. Positions always drop when the monthly "
                    "contract expires; this time 15,000 fewer went than normal, so more stayed open.\n\n"
                    f"- same: within {SAME:.0%} of the open interest normal for that week\n- higher / lower: more / fewer contracts "
                    "open than normal, but such a gap is common\n"
                    f"- far higher / far lower: over {index_weekly.ROLL_DEAD:.0%} away. Only then is somebody named in "
                    "'Futures: what happened'\n\n"
                    "Higher or lower is about the number of positions, not bullish or bearish.\n\n"
                    "Empty = an ordinary week. Only the week of a monthly expiry and the week after have a normal change.",
    "Open interest": "Futures contracts open at the end of the week, all months together.\n\nPoint at a number for the "
                     "near, next and far month.",
    "Options: what happened": "**Side** = which way the week's option trades leaned: ▲ BULLISH, ▼ BEARISH, ■ FLAT under "
                              "15% either way. **Second part** = what was most unusual about it.\n\n"
                              "- BULLISH: more calls bought, more puts sold, fewer calls sold, fewer puts bought\n"
                              "- BEARISH: more calls sold, more puts bought, fewer calls bought, fewer puts sold\n\n"
                              "More / fewer = against this index's average week of the past year. Selling is always the "
                              "biggest part of option trading, so its plain size would say nothing.\n\n"
                              "Read from each strike within 5% of the index, every session: open interest and premium "
                              "together. Every expiry counts, except a contract on its own last day.\n\n"
                              "It is this expiry week; 'Options stance' above is the last 5 sessions on the 17 strikes "
                              "nearest the index, so the two can differ.",
    "Options net": "**Which side had more option trades that week, and by how much.**\n\n"
                   "- Bullish trades: calls bought, puts sold\n- Bearish trades: calls sold, puts bought\n\n"
                   "**Example:** out of 100 contracts, 35 were bullish and 65 bearish. 35 − 65 = **−30%**: bearish trades "
                   "were ahead by 30 in every 100.\n\n"
                   f"- +100% = all bullish, 0% = equal, −100% = all bearish\n- +{FLOW_CUT:.0%} or more = BULLISH, −{FLOW_CUT:.0%} or "
                   "less = BEARISH, between = FLAT\n\n"
                   "It does not mean Nifty will fall 30%, or a 30% chance. It says what was traded, not what comes next.\n\n"
                   "Point at a number for the real contracts behind it. Closing a trade counts against its own kind.",
    "Index": "How far the index moved over the same week, in points and in %, from the close of the week before. Green = up, red = down.",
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
                              "named. Not on the day after either: positions are still being reopened, open interest rose on about "
                              "3 of 4 such days.",
    "Open interest change": "Futures contracts open at the end of the day minus the day before, all months. The days add up to "
                            "the whole week.\n\nPoint at a number for each month's change.",
    "Open interest": "Futures contracts open at the end of the day, all months together. On a monthly expiry day the contract that "
                     "settled at the close is no longer counted.\n\nPoint at a number for the "
                     "near, next and far month.",
    "Options: what happened": "The same reading as the week, for that day alone. It sat on the same side as the index on "
                              "99% of the days when both took a side (2022-26): it repeats the index's move, it does not confirm "
                              "it.",
    "Options net": "Bullish trades (calls bought, puts sold) minus bearish trades (calls sold, puts bought), out of every 100 "
                   "contracts that day.\n\n**Example:** 35 bullish, 65 bearish: 35 − 65 = **−30%**.\n\n"
                   "Busy days count more in the whole week, so it is not the average of the days.\n\nPoint at a number for "
                   "the real contracts behind it.",
    "Index": "The index's move that day, in points and in %. Green = up, red = down. The points add up to the whole week.",
}


def big(x: float) -> str:
    """12,34,567 contracts in words: '12.3 lakh', '2.1 crore'."""
    x = abs(x)
    return f"{x / 1e7:.1f} crore" if x >= 1e7 else f"{x / 1e5:.1f} lakh" if x >= 1e5 else f"{x:,.0f}"


def _n(x) -> str:
    return "—" if x is None else f"{x:+,.0f}"


def _points(k: dict) -> str:
    """'▼ -80 · -0.3%': the index's move; the arrow gives the colour."""
    x = k.get("pts")
    if x is None or k["ret"] is None:
        return "—"
    x = round(x)
    return f"{'▲' if x > 0 else '▼' if x < 0 else '■'} {f'{x:+,d}' if x else '0'} · {_move(k['ret'])}"


def _usual(k: dict) -> str:
    """The usual change, and whether open interest ended higher or lower than that would have left it."""
    u, got, now = k["oi_usual"], k["oi_chg"], k["oi"]
    if u is None:
        return ""
    if got is None or not now or now - got + u <= 0:
        return _n(u)
    gap = math.log(now / (now - got + u))             # the measure the label uses (index_weekly.weekly, ROLL_DEAD)
    word = "same" if abs(gap) <= SAME else ("far " if abs(gap) > index_weekly.ROLL_DEAD else "") + ("higher" if gap > 0 else "lower")
    return f"{_n(u)} · {word}"


def _fut(k: dict, extra: str = "") -> str:
    side = SIDE["fut"].get(k["fut"], "■ FLAT" if k["fut"] == "flat" else "—")
    return side + (f" · {k['who'] or extra}" if (k["who"] or extra) and side != "—" else "")


def _opt(k: dict) -> str:
    return (SIDE["opt"].get(k["opt"], {"flat": "■ FLAT", "quiet": "· too little traded"}.get(k["opt"], "—"))
            + (f" · {k['why']}" if k["why"] else ""))


def _cut(x: float) -> int:
    """Whole %, decimals cut (14.9% must not read as the 15% that makes a side); 0.9999999999999998 is 100."""
    return int(round(100 * x, 6))


def _net(x) -> str:
    return "—" if x is None else f"{_cut(x):+d}%"


def day_table(d: dict, week: dict, short: str) -> list[dict]:
    """The ticked week's sessions, then `week` = its own row from week_rows as the total."""
    out = []
    for r in d["rows"]:
        row = dict.fromkeys([short if c == "Index" else c for c in D_HELP], "—") | {"Day": f"{r['day']:%a %d %b}", short: _points(r)}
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
            out.append(f"{r['day']:%a %d %b}: {r['left']:,.0f} contracts of the expiring month settled at the close and dropped out of open interest. "
                       f"Without them it {'rose' if real >= 0 else 'fell'} by {abs(real):,.0f}.")
    for key, word in (("closed", "No trading"), ("to_come", "Still to come")):
        if d[key]:
            out.append(f"{word}: " + ", ".join(f"{x:%a %d %b}" for x in d[key]) + ".")
    return out


def month_card(r: dict, day: date, since: str) -> str:
    """The hover card of one row's open interest: near, next and far month, what settled, and the table's own total."""
    if not r.get("months") or r.get("oi") is None:
        return ""
    cell = lambda x, end=True, css="": (f'<td style="padding:2px 0 2px {14 if end else 0}px;'                 # noqa: E731
                                        f'text-align:{"right" if end else "left"};{css}">{x}</td>')
    line = lambda name, oi, chg, css="": ("<tr>" + cell(name, False, css) + cell(f"{oi:,.0f}", css=css)        # noqa: E731
                                          + cell(f"{100 * oi / r['oi']:.0f}%" if r["oi"] else "—", css=css) + cell(_n(chg), css=css) + "</tr>")
    name = {"near": "Near", "next": "Next", "far": "Far", "settled": "Settled", "other": "Other months"}
    rows = "".join(line(name[m["month"]] + (f" · {m['expiry']:%d %b %Y}" if m["expiry"] else ""), m["oi"], m["chg"]) for m in r["months"])
    head = "<tr>" + "".join(cell(x, i > 0, "opacity:.65") for i, x in enumerate(("Futures month", "Open", "Share", since))) + "</tr>"
    return (f'<div style="font-weight:600;margin-bottom:4px">Open interest, close of {day:%d %b %Y}</div>'
            f'<table style="border-collapse:collapse">{head}{rows}'
            + line("All months", r["oi"], r["oi_chg"], "border-top:1px solid #7cc8ff;font-weight:600") + "</table>")


def whole(parts: list, total: float) -> list[int]:
    """Shares as whole % that add up to `total` as the table shows it (`_net` cuts the decimals): each is rounded down, then
    the ones that lost most get 1 back. So no part is more than 1 off."""
    x = [round(100 * p, 6) for p in parts]
    out = [math.floor(v) for v in x]
    for i in sorted(range(len(x)), key=lambda i: out[i] - x[i])[:max(_cut(total) - sum(out), 0)]:
        out[i] += 1
    return out


LEG = {"cb": "Calls bought", "cs": "Calls sold", "pb": "Puts bought", "ps": "Puts sold"}
EXPIRIES = 4                # expiry lines on the card; they held 95% or more of every week's trades since 2024


def trade_card(r: dict, title: str, end: date) -> str:
    """The hover card of one row's Options net: the four kinds of trade, then the same net by expiry. `end` = the row's last day."""
    t = r.get("trades")
    if not t:
        return ""
    n, net = t["n"], r.get("share")
    tr = lambda c, css="": f'<tr{css and f" class={css}"}>' + "".join(f"<td>{x}</td>" for x in c) + "</tr>"        # noqa: E731
    pct = lambda q, tot: [f"{x:+d}%" for x in whole([v / n for v in q], tot)] if net is not None else ["—"] * len(q)  # noqa: E731
    sign = {"cb": 1, "cs": -1, "pb": -1, "ps": 1}
    kinds = [sign[x["leg"]] * x["q"] for x in t["legs"]]
    usual = [x["usual"] for x in t["legs"]]
    known = None not in usual
    norm = [f"{x:+d}%" for x in whole(usual, sum(usual))] if known else ["—"] * len(usual)
    out = tr(("Kind of trade", "Contracts", "Usual part", "Part of net"), "dim")
    out += "".join(tr((LEG[x["leg"]], _n(x["q"]), u, p)) for x, u, p in zip(t["legs"], norm, pct(kinds, net)))
    out += tr(("Options net", _n(sum(kinds)), _net(sum(usual)) if known else "—", _net(net)), "sum")

    top = sorted(sorted(t["exp"], key=lambda x: -x["n"])[:EXPIRIES], key=lambda x: x["expiry"])
    rest = [x for x in t["exp"] if x not in top]
    if len(rest) == 1:                                    # 'Other expiries (1)' would hide a name for nothing
        top, rest = sorted(top + rest, key=lambda x: x["expiry"]), []
    lines = [(f"{x['expiry']:%d %b %Y} · {'monthly' if x['monthly'] else 'weekly'}" + (" (expired)" if x["expiry"] <= end else ""),
              x["net"], x["n"]) for x in top]
    if rest:
        lines.append((f"Other expiries ({len(rest)})", sum(x["net"] for x in rest), sum(x["n"] for x in rest)))
    out += tr(("By expiry", "Net contracts", "Of all trades", "Part of net"), "dim")
    if r.get("last"):
        out += tr((f"{end:%d %b %Y} (last day, not counted)", "—", "—", "—"))
    out += "".join(tr((a, _n(b), f"{100 * c / n:.0f}%", p)) for (a, b, c), p in zip(lines, pct([x[1] for x in lines], net)))
    few = "" if net is not None else ". Too few for a %"
    return (f"<b>{title}</b><table>{out}</table><i>Contracts = opened minus closed. {n:,.0f} changed hands{few}.</i>")


# st.dataframe has no hover text for a cell, and draws its cells on a canvas. This reads the column under the mouse from the
# grid's own column widths (so a resized or scrolled table still works) and the row from its first cell's text (so a sorted one does).
_HOVER = """<script>
if (!window.__cellCards) { window.__cellCards = 1;
  const tip = document.createElement("div");
  tip.className = "cell-card";
  tip.style.cssText = "position:fixed;display:none;pointer-events:none;z-index:1000000;background:#1a1c24;color:#fafafa;"
    + "border:1px solid #4a4e5a;border-radius:8px;padding:9px 12px;font:13px 'Source Sans','Source Sans Pro',sans-serif;"
    + "font-variant-numeric:tabular-nums;white-space:nowrap;box-shadow:0 4px 16px rgba(0,0,0,.5)";
  document.body.appendChild(tip);
  const css = document.createElement("style");
  css.textContent = ".cell-card > b{font-weight:600}.cell-card > i{font-style:normal;opacity:.65;font-size:12px}"
    + ".cell-card > b + table{border-collapse:collapse;margin:4px 0}"
    + ".cell-card > b + table td{padding:2px 0 2px 14px;text-align:right}"
    + ".cell-card > b + table td:first-child{padding-left:0;text-align:left}"
    + ".cell-card tr.dim{opacity:.65}.cell-card tr.sum td{border-top:1px solid #7cc8ff;font-weight:600}"
    + ".cell-card tr.sum + tr.dim td{padding-top:10px !important}";
  document.head.appendChild(css);
  const KIND = {"Open interest": 0, "Open interest change": 0, "Options net": 1};      // column -> which of the row's cards
  const grid = c => {
    const k = Object.keys(c).find(k => k.startsWith("__reactFiber$"));
    for (let f = k && c[k], i = 0; f && i < 40; f = f.return, i++) {
      const p = f.memoizedProps;
      if (p && Array.isArray(p.columns) && p.columns.length && p.columns[0].width !== undefined) return p;
    }
  };
  const name = k => (k.title || "").replace(/^[\\u2191\\u2193]\\s*/, "");          // a sorted column's title starts with an arrow
  const card = e => {
    const df = e.target.closest && e.target.closest('[data-testid="stDataFrame"]');
    const box = df && df.closest('[data-testid="stVerticalBlock"]');
    const data = box && box.querySelector(".cell-cards");
    const c = data && df.querySelector('canvas[data-testid="data-grid-canvas"]'), p = c && grid(c);
    if (!p) return "";
    const r = c.getBoundingClientRect(), s = df.querySelector(".dvn-scroller");
    const x = e.clientX - r.left, y = e.clientY - r.top - 35 + (s ? s.scrollTop : 0);
    if (x < 0 || y < 0 || e.clientY > r.bottom) return "";
    let at = 0, hit = null;                                   // frozen columns stay put, the rest scroll under them
    p.columns.forEach((k, i) => {
      if (i === (p.freezeColumns || 0)) at -= s ? s.scrollLeft : 0;
      if (!hit && x >= at && x < at + k.width) hit = k;
      at += k.width;
    });
    if (!hit || !(name(hit) in KIND)) return "";
    const first = p.columns.findIndex(k => /^(Week|Day)\\b/.test(name(k)));
    const row = Math.floor(y / 35), cell = c.querySelector(`[id="glide-cell-${first}-${row}"]`);
    try {                      // scrolled sideways the first cell is no longer on the page: then ask the grid for it
      const text = cell ? cell.textContent : p.getCellContent([first, row]).displayData;
      return JSON.parse(data.dataset.cards)[text.replace(/^[\u25b8\u25be] /, "")][KIND[name(hit)]] || "";
    } catch { return ""; }
  };
  document.addEventListener("mousemove", e => {
    const h = card(e);
    if (!h) { tip.style.display = "none"; return; }
    if (tip.__h !== h) { tip.innerHTML = h; tip.__h = h; }
    tip.style.display = "block";
    const w = tip.offsetWidth, t = tip.offsetHeight;
    tip.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - w - 8)) + "px";
    tip.style.top = (e.clientY + 18 + t > innerHeight ? Math.max(4, e.clientY - t - 10) : e.clientY + 18) + "px";
  }, {passive: true});
  for (const n of ["scroll", "click", "mouseout"]) document.addEventListener(n, e => {
    if (n !== "mouseout" || !e.relatedTarget) tip.style.display = "none"; }, true);
}
</script>"""


def _hover_table(rows: list[dict], cards: list[tuple], *a, extra: str = "", **k) -> None:
    """The table, with `cards[i]` = (open interest card, options card) shown while the mouse is on that cell of row i."""
    c = next(iter(rows[0]))
    text = {r[c].removeprefix("▸ ").removeprefix("▾ "): x for r, x in zip(rows, cards) if any(x)}
    with st.container(gap=None):
        _table(rows, *a, **k)
        st.html(extra + f'<div class="cell-cards" style="height:0" data-cards="{html.escape(json.dumps(text))}"></div>' + _HOVER,
                unsafe_allow_javascript=True)


def week_rows(weeks: list[dict], days: dict, short: str) -> list[dict]:
    out = []
    for k in weeks:
        out.append({
            WEEK: week_span(k, days[k["end"]], k["end"].year != weeks[0]["end"].year) + (" · monthly" if k["expiry"] else ""),
            "Futures: what happened": _fut(k), "Open interest change": _n(k["oi_chg"]), "Usual change": _usual(k),
            "Open interest": "—" if k["oi"] is None else f"{k['oi']:,.0f}",
            "Options: what happened": _opt(k), "Options net": _net(k["share"]), short: _points(k)})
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
    got = [k for k in weeks if k["to"] >= since]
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
                    x = cached_index_weekly(day, sym, lot, latest, weeks_to_read(since - timedelta(days=7), day))
                got = known_weeks(x.get("weeks") or [], since)
            except Exception:                                       # noqa: BLE001 - the usual weeks stand
                got = []
            if got:
                v = {"weeks": got, "days": x["days"]}
                a = x["days"][got[-1]["end"]]["rows"][0]["day"]
                late = got[-1]["from"] > since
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
        x[WEEK] = ("▾ " if i == cur else "▸ ") + x[WEEK]
    help_ = W_HELP | {name: W_HELP["Index"]}
    chips = ("Futures: what happened", "Options: what happened", name)
    # cut to what the cells hold: together they fit the user's screen (1,196 pixels), so the index stays in sight
    wide = {WEEK: 237, "Day": 210, "Futures: what happened": 166, "Options: what happened": 205, "Open interest change": 140,
            "Usual change": 125, "Open interest": 95, "Options net": 84, name: 110 if sym == "NIFTY" else 125}
    keys = [k for k, _ in board._keys(prefix, day, cur)]
    cards = [(month_card(k, k["end"], "Change in the week"), trade_card(k, f"Options net, week to {k['end']:%d %b %Y}", k["end"]))
             for k in v["weeks"]]
    if cur is None:
        _hover_table(rows, cards, help_, chips, wide, key=keys[0])
        st.caption("☑ Tick a week on the left to see what happened on each day of it.")
        return
    n = ids.index(cur) + 1
    k = v["weeks"][n - 1]
    d = v["days"][k["end"]]
    _hover_table(rows[:n], cards[:n], help_, chips, wide, key=keys[0], tick=n - 1)
    with st.container(border=True):
        # Close sits beside the title: at the far right the table's hover toolbar covers it
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"##### {name} day by day — {week_span(k, d, True)}", width="content")
            st.button("Close", icon=":material/close:", key=f"ip_week_close_{sym}", on_click=board._close,
                      args=(_WEEK, ctx), width="content", help="Fold the days away (or untick the week).")
        days = day_table(d, rows[n - 1], name)
        # a light blue line sets the whole-week row apart from the days
        _hover_table(days, [(month_card(r, r["day"], "Change that day"), trade_card(r, f"Options net, {r['day']:%a %d %b %Y}", r["day"]))
                            for r in d["rows"]] + [cards[n - 1]],
                     D_HELP | {name: D_HELP["Index"]}, chips, wide, extra=board._lines_above([len(days) - 1], len(days)))
        for line in day_text(name, d, k):
            st.markdown(line)
    if n < len(rows):
        _hover_table(rows[n:], cards[n:], help_, chips, wide, key=keys[1])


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
               "index's own move in 97% of the weeks when both took a side." + ("" if lot else " Lot size unknown: positions are in shares."))
