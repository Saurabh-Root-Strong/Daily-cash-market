"""
Data health check — scans all tables for gaps against bhavcopy trading days.

Grace periods:
  fpi_nsdl_flows : 2 days  (NSDL publishes 1-2 days late — expected, no alert)
  bulk_block_deals: 1 day  (NSE files late deals into the prior session)
  everything else: 0 days  (direct NSE archive URLs, same-day available)

The trading calendar is corroborated across feeds rather than taken from
daily_data — see run_health_check for why that distinction cost a full session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List

from src.data.repository import query_dataframe

__all__ = ["DataHealth", "SourceStatus", "run_health_check"]

# ── Configuration ─────────────────────────────────────────────────────────────

_SOURCES = {
    "daily_data":            ("Bhavcopy",       0),
    "fao_participant":       ("FAO Participant", 0),
    "fii_derivatives_stats": ("FII Statistics",  0),
    "fno_bhavcopy":          ("FNO Bhavcopy",    0),
    "index_data":            ("Index Data",      0),
    "fpi_nsdl_flows":        ("FPI Flows",       2),   # NSDL lag — 2-day grace
    "bulk_block_deals":      ("Bulk/Block Deals", 1),  # NSE files late deals
}


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SourceStatus:
    table:         str
    label:         str
    latest_date:   date | None
    missing_dates: List[date]   # trading days with bhavcopy but missing here
    grace_days:    int
    hidden_dates:  List[date] = field(default_factory=list)   # rows are there, but a lookup by date misses them
    error:         str | None = None                          # the check itself failed: nothing is known

    @property
    def critical_missing(self) -> List[date]:
        """Missing dates outside the grace period — these need fixing."""
        today = date.today()
        return [d for d in self.missing_dates
                if (today - (d.date() if hasattr(d, "date") else d)).days > self.grace_days]

    @property
    def level(self) -> str:
        """'ok' | 'warn' | 'error'"""
        if self.hidden_dates:
            return "error"
        if self.error:
            return "warn"
        if not self.critical_missing:
            if self.missing_dates:
                return "warn"   # within grace period
            return "ok"
        return "error"

    @property
    def status_icon(self) -> str:
        return {"ok": "✅", "warn": "⚠️", "error": "❌"}[self.level]

    @property
    def problem(self) -> str:
        """One line in plain words; '' when all is well."""
        def days(xs):
            return ", ".join(f"{d:%d %b}" for d in xs)
        if self.hidden_dates:
            out = (f"the figures for {days(self.hidden_dates)} are stored, but searches by date miss them "
                   "(broken date index)")
            return out + (f"; missing {days(self.critical_missing)}" if self.critical_missing else "")
        if self.error:
            return f"could not be checked ({self.error})"
        if self.critical_missing:
            return f"missing {days(self.critical_missing)}"
        return f"not in yet: {days(self.missing_dates)} (this source is usually late)" if self.missing_dates else ""

    @property
    def fix(self) -> str:
        """The command that repairs THIS problem; '' when there is nothing to run."""
        if self.hidden_dates:
            return f"python scripts/rebuild_indexes.py --table {self.table} --apply"
        if self.error or not self.critical_missing:
            return ""
        if self.table == "fpi_nsdl_flows":          # NSDL's monthly page serves the current month only
            first = date.today().replace(day=1)
            return ("python -m src.cli fetch-fpi-monthly" if min(self.critical_missing) >= first else
                    "python -m src.cli import-fpi (after saving NSDL's Excel for that month in data/fpi_imports)")
        if self.table == "daily_data":
            return "python -m src.cli backfill 15"
        if self.table == "bulk_block_deals":
            return "python -m src.cli daily"
        return "python -m src.cli fill-gaps 10"


@dataclass
class DataHealth:
    as_of:          date
    trading_days:   List[date]
    sources:        dict[str, SourceStatus] = field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        return all(s.level in ("ok", "warn") for s in self.sources.values())

    @property
    def has_errors(self) -> bool:
        return any(s.level == "error" for s in self.sources.values())

    @property
    def error_sources(self) -> List[SourceStatus]:
        return [s for s in self.sources.values() if s.level == "error"]

    @property
    def warn_sources(self) -> List[SourceStatus]:
        return [s for s in self.sources.values() if s.level == "warn"]


def _hidden(table: str, stored: dict) -> List[date]:
    """Dates whose rows an ordinary search (WHERE trade_date = ...) does not all return."""
    days = sorted(stored)
    if not days:
        return []
    got = query_dataframe(" UNION ALL ".join(
        f"SELECT {i} AS i, COUNT(*) AS n FROM {table} WHERE trade_date = DATE '{d}'" for i, d in enumerate(days)))
    seen = dict(zip(got["i"], got["n"]))
    return [d for i, d in enumerate(days) if int(seen.get(i, 0)) != stored[d]]


# ── Core function ─────────────────────────────────────────────────────────────

def run_health_check(lookback_days: int = 10) -> DataHealth:
    """
    Check all data tables for the last `lookback_days` trading days.
    Uses bhavcopy (daily_data) as the ground truth for which days are trading days.
    """
    today = date.today()

    # Ground truth: a session counts as a trading day if ANY independent NSE feed
    # saw it -- not daily_data alone.
    #
    # Why this changed: daily_data used to be both the yardstick and one of the
    # things measured, so a session missing from daily_data was not a trading day
    # BY DEFINITION and every table scored complete. On 2026-09-17 the daily job
    # died on a DuckDB lock, daily_data/index_data/fno_bhavcopy/fii all lost the
    # session, bulk_block_deals kept its 216 rows -- and this function reported
    # "Data health OK", which is what the daily log then printed. A hole in the
    # yardstick is invisible to a yardstick. Corroborating across feeds means any
    # ONE surviving feed exposes the gap in the others.
    cutoff = today - timedelta(days=lookback_days * 2)   # extra buffer for weekends
    _CALENDAR_TABLES = ("daily_data", "index_data", "fno_bhavcopy", "bulk_block_deals")
    union_sql = " UNION ".join(
        f"SELECT DISTINCT trade_date FROM {t} WHERE trade_date >= '{cutoff}'"
        for t in _CALENDAR_TABLES
    )
    try:
        all_trading = query_dataframe(
            f"SELECT trade_date FROM ({union_sql}) ORDER BY trade_date DESC "
            f"LIMIT {lookback_days}"
        )["trade_date"].tolist()
    except Exception:
        # A missing table must not blind the check; fall back to the old yardstick.
        all_trading = query_dataframe(
            f"SELECT DISTINCT trade_date FROM daily_data "
            f"WHERE trade_date >= '{cutoff}' ORDER BY trade_date DESC "
            f"LIMIT {lookback_days}"
        )["trade_date"].tolist()

    trading_set = set(all_trading)

    health = DataHealth(as_of=today, trading_days=sorted(all_trading))

    for table, (label, grace) in _SOURCES.items():
        try:
            if not all_trading:
                health.sources[table] = SourceStatus(
                    table=table, label=label, latest_date=None,
                    missing_dates=[], grace_days=grace
                )
                continue

            # Read the table itself: arithmetic on the column keeps DuckDB off the date index. A broken index
            # returns no rows and no error, which used to be reported here as "missing" (Dec 2026, FPI flows).
            cutoff_str = str(min(all_trading))
            raw = query_dataframe(
                f"SELECT trade_date, COUNT(*) AS n FROM {table} "
                f"WHERE (trade_date + INTERVAL 0 DAY) >= TIMESTAMP '{str(cutoff_str)[:10]}' GROUP BY 1")
            stored = {(d.date() if hasattr(d, "date") else d): int(n) for d, n in zip(raw["trade_date"], raw["n"])}
            present = set(stored)
            trading_norm = {(d.date() if hasattr(d, "date") else d) for d in trading_set}
            latest = max(present) if present else None
            missing = sorted(d for d in trading_norm if d not in present)

            health.sources[table] = SourceStatus(
                table=table, label=label, latest_date=latest,
                missing_dates=missing, grace_days=grace, hidden_dates=_hidden(table, stored)
            )
        except Exception as exc:                                    # noqa: BLE001
            # A table that does not exist has nothing in it. Any other failure (a locked file, low memory) says
            # nothing about the data, so it must not be shown as ten missing sessions.
            gone = "does not exist" in str(exc)
            health.sources[table] = SourceStatus(
                table=table, label=label, latest_date=None, grace_days=grace,
                missing_dates=sorted((d.date() if hasattr(d, "date") else d) for d in all_trading) if gone else [],
                error=None if gone else type(exc).__name__,
            )

    return health
