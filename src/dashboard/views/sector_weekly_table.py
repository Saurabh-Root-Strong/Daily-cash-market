"""
Sector Performance: a sector's or subsector's 'Weeks' box, under its row. The last 12 weeks (or since a picked date), one
row each with the columns of the row itself; a ticked week opens its days. Rules: src/analytics/sector_weekly.py. The box
is Index Performance's (bucket_weekly_table); this file tells it what a sector's row holds.
"""
from __future__ import annotations

import importlib
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst
from src.analytics import sector_weekly
from src.dashboard.views import bucket_weekly_table as box

importlib.reload(sector_weekly)                 # the running server re-reads src/dashboard only (see player_weekly_table)

MOVE = box.MOVE
FLAGS = "What changed today"
FIRST_DAY = date(2018, 8, 1)               # the page's own back date starts here: before it no label exists
_FIRST = {
    "Week": "**From one Nifty expiry to the next: Wednesday to Tuesday** (Friday to Thursday until August 2025), as on Index "
            "Performance and Big Players. Shown: first and last trading day, and how many. 'monthly expiry' = the monthly stock "
            "contracts settled in that week. 'so far' = the week is not over.\n\n**Every column but Price move is the reading at the close of the "
            "week's LAST trading day**, exactly as this page showed it that evening. Tick a week to see each day.\n\n"
            "Which stocks belong to the row is today's list on every date; their weights are each day's own.\n\n"
            "**A description, not a call.** {}",
    "Day": box._FIRST["Day"],
    MOVE: "How far the row's price moved in that time: built from its stocks' cash-market returns (splits and bonuses taken "
          "out) with the weights Master stance uses, the days compounded.",
}
_TOLD = {"sector": "Following Master stance sector by sector earned nothing over 2018-26 (t {:+.1f}).".format(
             sst.VERDICT["excess_10"][1]),
         "sub": "A subsector leading its sector did not keep leading over the next two weeks (2018-26, t {:+.1f}).".format(
             sst.SUB_STUDY["lead_lag_10"][1])}


def _side(r: dict | None) -> str | None:
    return ((r or {}).get("row") or {}).get("stance")


def _blocks(days: tuple) -> list:
    """Fixed 13-week blocks, newest first: a new start date re-reads one block, not all."""
    out: dict = {}
    for d in days:
        out.setdefault(d.toordinal() // 91, []).append(d)
    return [tuple(x) for x in out.values()]


class Sector:
    """What the weeks box needs to know about one row of Sector Performance."""
    who, side = "Master stance", staticmethod(_side)

    def __init__(self, sector: str, sub: str, day: date, latest: date, mode: str):
        self.sector, self.sub, self.day, self.latest = sector, sub, day, latest
        self.level, self.name = ("sub", f"{sector} › {sub}") if sub else ("sector", sector)
        self.tag, self.since_key, self.first = f"{mode}_{self.name}", f"{mode}_bw_since_{self.level}", FIRST_DAY

    def _read(self, days: tuple, bar=None) -> dict:
        from src.dashboard.cache.queries import cached_sector_readings
        out, parts = {}, _blocks(days)
        for i, p in enumerate(parts):
            if bar is not None and len(parts) > 4:
                bar.progress(i / len(parts), f"Reading {len(days)} weeks, newest first…")
            out |= cached_sector_readings(p, self.latest, self.sector, self.sub)
        return out

    def weekly(self, n: int, bar=None) -> dict:
        from src.dashboard.cache.queries import cached_sector_weeks
        v = cached_sector_weeks(self.day, self.latest, self.sector, self.sub, n)
        # weeks before the first label are cut from the table anyway: not worked out
        ends = tuple(k["end"] for k in v["weeks"] if k["end"] >= FIRST_DAY)
        v = v | {"weeks": [k for k in v["weeks"] if k["end"] >= FIRST_DAY]}
        return v | {"read": self._read(ends, bar)}

    def readings(self, days: tuple) -> dict:
        from src.dashboard.cache.queries import cached_sector_readings
        return cached_sector_readings(days, self.latest, self.sector, self.sub)

    def load(self, read: dict, days: tuple, bar=None) -> tuple:
        """({day: options}, notes)."""
        from src.dashboard.cache.queries import cached_sector_positions
        out, parts, bad = {d: {"_day": d} for d in days}, _blocks(days), None
        for i, p in enumerate(parts):
            if bar is not None and len(parts) > 4:
                bar.progress(i / len(parts), f"Reading the options of {len(days)} weeks, newest first…")
            try:
                for d, r in cached_sector_positions(p, self.latest, self.sector, self.sub).items():
                    out[d] |= r
            except Exception as e:                                      # noqa: BLE001 - the other columns stand
                bad = type(e).__name__
                for d in p:
                    out[d]["_err"] = bad
        return out, [f"options not read for some weeks ({bad}): the other columns stand"] if bad else []

    def rows(self, names: list, first: str, rets: list, read: dict, days: list, slow: dict | None) -> pd.DataFrame:
        from src.dashboard.views import index_performance as ip
        from src.dashboard.views import sector_stance_board as board
        t, blank = [], {c: "—" for c in self.helps(first)}
        for d in days:
            r = read.get(d) or {}
            near, nxt = (board._fno_tags(r.get("fno") or {}, None if slow is None else slow.get(d) or {"_day": d}, self.level,
                                         self.sub or self.sector, self.sector)[s] for s in ("near", "next"))
            c = {} if not r.get("row") else board._cells(next(pd.DataFrame([r["row"]]).itertuples()), self.level)
            c["Master stance"] = [f"F{c.get('Master stance', '—')}"]
            t.append(blank | c | {ip.ND: ip._next_cell(r.get("nd")), ip.DLV: ip._next_cell(r.get("dlv")),
                                  board.NEAR: near, board.NEXT: nxt})
        out = pd.DataFrame(t).assign(**{first: names, MOVE: [
            np.nan if x is None or not np.isfinite(x) else round(100 * x, 1) + 0.0 for x in rets]})
        return out[list(self.helps(first))]

    def helps(self, first: str) -> dict:
        """The page's own hover texts. Flags belong to one session, so only the days' table has them."""
        from src.dashboard.views import index_performance as ip
        from src.dashboard.views import sector_stance_board as board
        src, rel = (board._SUB_HELP, "vs sector") if self.sub else (board._HELP, "vs market")
        cols = [ip.ND, "Master stance", board.HP, board.NEAR, board.NEXT, ip.DLV, "Since the flip",
                *([FLAGS] if first == "Day" else []), rel, "Breadth", "Driven by", "21-session move", "Signal strength",
                "Stocks", ip.TV]
        return {first: _FIRST[first].replace("{}", _TOLD[self.level]), MOVE: _FIRST[MOVE]} | {c: src[c] for c in cols}

    def tagged(self, c: str) -> bool:
        from src.dashboard.views import index_performance as ip
        from src.dashboard.views import sector_stance_board as board
        return c in (ip.ND, ip.DLV, board.NEAR, board.NEXT)

    def draw(self, rows: pd.DataFrame, helps: dict, key: str, opened: str | None = None, tick: int | None = None,
             whole: pd.DataFrame | None = None, spare: int = 3):
        from src.dashboard.views import index_performance as ip
        from src.dashboard.views import sector_stance_board as board
        whole, first = rows if whole is None else whole, rows.columns[0]
        sty = board._style(rows, "vs sector" if self.sub else "vs market")
        if opened:
            sty = sty.map(lambda v: board._OPEN_BG if v == opened else "", subset=[first])
        cfg = board._config(whole, helps, True) | {
            MOVE: st.column_config.NumberColumn(MOVE, help=helps[MOVE], format="%+.1f%%", width=86),
            first: st.column_config.TextColumn(first, help=helps[first], width=ip._fit(whole, first))}
        sel = dict(on_select="rerun", selection_mode="single-row", key=key,
                   selection_default={"selection": {"rows": [tick]}} if tick is not None else None) if key else {}
        return st.dataframe(sty, hide_index=True, width="stretch", height=35 + 35 * len(rows) + spare, placeholder="—",
                            column_config=cfg, **sel)

    def notes(self, read: dict, weeks: list) -> list:
        ends, out = [k["end"] for k in weeks], []
        bare = [d for d in ends if not (read.get(d) or {}).get("fno")]
        old = [d for d in bare if pd.Timestamp(d) < sf.FIRST]
        if old:
            out.append("no futures | options before January 2022: the F&O record starts there")
        if len(bare) > len(old):
            out.append("no futures | options for " + ", ".join(f"{d:%d %b %Y}" for d in bare if d not in old)
                       + ": that day's F&O file is not in")
        return out


def render(sector: str, sub: str, day: date, latest: date, close: tuple, mode: str = "sp") -> None:
    box.show(Sector(sector, sub, day, latest, mode), close)
