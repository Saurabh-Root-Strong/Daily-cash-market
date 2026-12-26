"""
Ingestion orchestrator — coordinates fetchers, repository, and logging.

Design principles:
  - Accepts client and repo via parameters (dependency injection) so tests can
    substitute fakes without touching global state.
  - run_daily_job() and run_backfill() are the only entry points called by CLI.
  - fetch_one_date() is the atomic unit: bhavcopy → upsert → delivery → update.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd

from src.core.logging import get_logger
from src.data.repository import MarketDataRepository, get_repository
from src.ingestion.bhavcopy_fetcher import BhavCopyFetcher
from src.ingestion.delivery_fetcher import DeliveryFetcher
from src.ingestion.fao_fetcher import FAOParticipantFetcher
from src.ingestion.fii_stats_fetcher import FIIStatsFetcher
from src.ingestion.fno_bhavcopy_fetcher import FNOBhavCopyFetcher
from src.ingestion.fpi_nsdl_fetcher import fetch_fpi_monthly
from src.ingestion.http_client import NSEHttpClient
from src.ingestion.index_fetcher import IndexFetcher

__all__ = [
    "fetch_one_date", "run_daily_job", "run_backfill",
    "run_index_backfill", "run_fao_backfill", "run_fii_stats_backfill",
    "run_fno_backfill", "seed_sectors",
]

log = get_logger(__name__)

_MAX_LOOKBACK_DAYS = 7

# NSE serves date-addressable UDiFF F&O bhavcopy zips
# (BhavCopy_NSE_FO_..._{YYYYMMDD}_F_0000.csv.zip) on nsearchives. This is NOT a
# rolling retention window — it is the whole UDiFF era, kept permanently.
# Bisected 2026-08-05: 2023-12-28 → 404, 2024-01-01 → 200 (1.68 MB), and every
# probe from there to today returns a full payload (2024-07-24, two years old,
# serves 1.37 MB). The earlier "~1 year / 330 days" reading was an artifact of
# only ever probing inside one year; it silently blocked every backfill older
# than that, which is why 2024-07-24..2024-11-29 stayed empty. The real bound is
# the format start date below — before it, only the retired FNO_BC*.DAT and
# fo*.zip formats existed, which need the manual import path.
_FNO_UDIFF_FIRST_DATE = date(2024, 1, 1)


def _weekdays_back(n: int) -> list[date]:
    """Return the n most-recent weekdays (Mon–Fri) before today."""
    result: list[date] = []
    d = date.today()
    while len(result) < n:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            result.append(d)
    return result


def fetch_one_date(
    trade_date: date,
    client: NSEHttpClient,
    repo: Optional[MarketDataRepository] = None,
) -> tuple[str, int]:
    """
    Fetch bhavcopy + delivery for one trading date.

    Returns
    -------
    (status, rows_inserted)
      status in {"success", "skipped", "error"}
    """
    repo = repo or get_repository()
    t0 = time.perf_counter()

    try:
        bhavcopy_df = BhavCopyFetcher(client).fetch(trade_date)
        if bhavcopy_df.empty:
            repo.log_run("daily", trade_date, "skipped", 0, "No bhavcopy data",
                         time.perf_counter() - t0)
            return "skipped", 0

        rows = repo.upsert_daily_data(bhavcopy_df)
        log.info("Inserted %d bhavcopy rows for %s", rows, trade_date)

        delivery_df = DeliveryFetcher(client).fetch(trade_date)
        if not delivery_df.empty:
            repo.update_delivery_data(delivery_df)
            log.info("Updated delivery data for %s", trade_date)

        # Fetch index data (niftyindices.com — independent of NSE bhavcopy)
        try:
            idx_df = IndexFetcher().fetch(trade_date)
            if not idx_df.empty:
                repo.upsert_index_data(idx_df)
                log.info("Inserted %d index rows for %s", len(idx_df), trade_date)
        except Exception as idx_exc:
            log.warning("Index fetch failed for %s: %s", trade_date, idx_exc)

        # Fetch F&O participant-wise OI + Volume (non-fatal — separate data source)
        try:
            fao_df = FAOParticipantFetcher(client).fetch(trade_date)
            if not fao_df.empty:
                repo.upsert_fao_data(fao_df)
                log.info("Inserted %d F&O participant rows for %s", len(fao_df), trade_date)
        except Exception as fao_exc:
            log.warning("F&O participant fetch failed for %s: %s", trade_date, fao_exc)

        # Fetch FII Derivatives Statistics (non-fatal — buy/sell value by contract type)
        try:
            fii_stats_df = FIIStatsFetcher(client).fetch(trade_date)
            if not fii_stats_df.empty:
                repo.upsert_fii_stats(fii_stats_df)
                log.info("Inserted %d FII stats rows for %s", len(fii_stats_df), trade_date)
        except Exception as fii_exc:
            log.warning("FII stats fetch failed for %s: %s", trade_date, fii_exc)

        # Fetch FNO Bhavcopy — date-addressable UDiFF zips are served by NSE for
        # the entire UDiFF era (2024-01-01 onwards), so any date at or after the
        # format start is fetchable (the daily path only ever hits recent dates;
        # deeper dates arrive via backfill).
        # The no-date API is skipped for historical dates (fetcher handles this).
        try:
            from datetime import date as _date
            if _FNO_UDIFF_FIRST_DATE <= trade_date <= _date.today():
                fno_df = FNOBhavCopyFetcher(client).fetch(trade_date)
                if not fno_df.empty:
                    repo.upsert_fno_bhavcopy(fno_df)
                    log.info("Inserted %d FNO bhavcopy rows for %s", len(fno_df), trade_date)
        except Exception as fno_exc:
            log.warning("FNO bhavcopy fetch failed for %s: %s", trade_date, fno_exc)

        duration = time.perf_counter() - t0
        repo.log_run("daily", trade_date, "success", rows, None, duration)
        return "success", rows

    except Exception as exc:
        duration = time.perf_counter() - t0
        log.error("Failed to process %s: %s", trade_date, exc, exc_info=True)
        repo.log_run("daily", trade_date, "error", 0, str(exc), duration)
        return "error", 0


def _dates_without_delivery(repo: MarketDataRepository, since: date) -> set:
    """Sessions whose prices are in but whose delivery file (a separate download) is not: under half the EQ rows."""
    try:
        q = repo.query("""SELECT trade_date FROM daily_data WHERE series = 'EQ' AND trade_date >= ?
                          GROUP BY trade_date HAVING COUNT(deliv_per) < 0.5 * COUNT(*)""", [since])
        return {d.date() if hasattr(d, "date") else d for d in q["trade_date"]}
    except Exception as e:
        log.warning("Delivery gap check failed: %s", e)
        return set()


def _fill_supplementary_gaps(
    client: NSEHttpClient,
    repo: MarketDataRepository,
    lookback_days: int = 10,
) -> None:
    """
    Scan last `lookback_days` trading days and fill any gaps in supplementary
    tables (FAO, FII stats, Index data, FNO bhavcopy).  Bhavcopy presence is the
    gate — we only attempt a fill when bhavcopy already exists for that date.

    FNO bhavcopy is treated like the other supplementary tables: UDiFF zips are
    served by NSE for ~1 year, so the whole `lookback_days` scan is recoverable.
    Holes older than the scan window are recovered on demand via `run_fno_backfill`.
    FPI flows are excluded: NSDL 1-2 day lag is expected — no alert needed.
    """
    target_dates = _weekdays_back(lookback_days)
    bhavcopy_dates = repo.get_dates_present(target_dates)

    fao_dates = repo.get_distinct_dates("fao_participant")
    fii_dates = repo.get_distinct_dates("fii_derivatives_stats")
    idx_dates = repo.get_distinct_dates("index_data")
    fno_dates = repo.get_distinct_dates("fno_bhavcopy")
    no_delivery = _dates_without_delivery(repo, min(target_dates)) if target_dates else set()

    gaps_filled = 0
    for d in sorted(target_dates):
        if d not in bhavcopy_dates:
            continue  # Not a trading day — skip

        needs_fao = d not in fao_dates
        needs_fii = d not in fii_dates
        needs_idx = d not in idx_dates
        needs_fno = d not in fno_dates
        needs_dlv = d in no_delivery

        if not (needs_fao or needs_fii or needs_idx or needs_fno or needs_dlv):
            continue

        log.info("Supplementary gap for %s — FAO=%s  FII=%s  Index=%s  FNO=%s  Delivery=%s",
                 d, needs_fao, needs_fii, needs_idx, needs_fno, needs_dlv)

        if needs_dlv:
            try:
                df = DeliveryFetcher(client).fetch(d)
                if not df.empty:
                    repo.update_delivery_data(df)
                    log.info("Gap-filled delivery for %s (%d rows)", d, len(df))
                    gaps_filled += 1
                else:
                    log.info("Delivery gap-fill %s: NSE returned empty", d)
            except Exception as e:
                log.warning("Delivery gap-fill failed %s: %s", d, e)
            time.sleep(0.4)

        if needs_fao:
            try:
                df = FAOParticipantFetcher(client).fetch(d)
                if not df.empty:
                    repo.upsert_fao_data(df)
                    log.info("Gap-filled FAO for %s (%d rows)", d, len(df))
                    gaps_filled += 1
                else:
                    log.info("FAO gap-fill %s: NSE returned empty", d)
            except Exception as e:
                log.warning("FAO gap-fill failed %s: %s", d, e)
            time.sleep(0.4)

        if needs_fii:
            try:
                df = FIIStatsFetcher(client).fetch(d)
                if not df.empty:
                    repo.upsert_fii_stats(df)
                    log.info("Gap-filled FII stats for %s (%d rows)", d, len(df))
                    gaps_filled += 1
                else:
                    log.info("FII-stats gap-fill %s: NSE returned empty", d)
            except Exception as e:
                log.warning("FII-stats gap-fill failed %s: %s", d, e)
            time.sleep(0.4)

        if needs_idx:
            try:
                df = IndexFetcher().fetch(d)
                if not df.empty:
                    repo.upsert_index_data(df)
                    log.info("Gap-filled Index data for %s (%d rows)", d, len(df))
                    gaps_filled += 1
                else:
                    log.info("Index gap-fill %s: returned empty", d)
            except Exception as e:
                log.warning("Index gap-fill failed %s: %s", d, e)
            time.sleep(0.4)

        if needs_fno:
            try:
                df = FNOBhavCopyFetcher(client).fetch(d)
                if not df.empty:
                    repo.upsert_fno_bhavcopy(df)
                    log.info("Gap-filled FNO bhavcopy for %s (%d rows)", d, len(df))
                    gaps_filled += 1
                else:
                    log.info("FNO gap-fill %s: NSE returned empty", d)
            except Exception as e:
                log.warning("FNO gap-fill failed %s: %s", d, e)
            time.sleep(0.4)

    if gaps_filled:
        log.info("Supplementary gap-fill complete: %d tables updated", gaps_filled)


def _fetch_deals_window(days: int = 10) -> None:
    """Refresh bulk deals, block deals and short selling for the last `days`."""
    from src.data.repository import upsert_deals, upsert_short_selling
    from src.ingestion.deals_fetcher import DealsFetcher, DEAL_TYPES

    end = date.today()
    start = end - timedelta(days=days)
    fetcher = DealsFetcher()
    for option in DEAL_TYPES:
        df = fetcher.fetch_deals(option, start, end)
        # clear_range so a deal NSE has since retracted disappears from our copy too
        n = upsert_deals(df, clear_range=(start, end))
        log.info("%s %s..%s: %d rows", option, start, end, n)
    ss = fetcher.fetch_short_selling(start, end)
    log.info("short_selling %s..%s: %d rows", start, end, upsert_short_selling(ss))


def _fetch_slb_window(days: int = 7) -> None:
    """Refresh SLB bhavcopy + open positions for the last `days` calendar days.

    Re-pulling a few days (not just today) self-heals a session missed to a
    transient failure; upsert_slb deletes by date, so a re-pull is not a duplicate.
    """
    from src.data.repository import upsert_slb
    from src.ingestion.slb_fetcher import SLBFetcher

    fetcher = SLBFetcher()
    end = date.today()
    d = end - timedelta(days=days)
    while d <= end:
        if d.weekday() < 5:
            bhav, opos = fetcher.fetch_day(d)
            if not opos.empty:
                log.info("SLB %s: %d rows", d, upsert_slb(bhav, opos))
        d += timedelta(days=1)

    # Corporate actions, last 30 days (NSE revises late). The endpoint serves ex-dates
    # only up to ~the next session, so a split is known at most a day ahead. Replace
    # only the span actually returned, so nothing beyond it is ever deleted.
    try:
        from src.data.repository import upsert_corp_actions
        from src.ingestion.corp_actions_fetcher import fetch_corporate_actions
        ca = fetch_corporate_actions(end - timedelta(days=30), end + timedelta(days=7))
        if not ca.empty:
            lo, hi = end - timedelta(days=30), ca["ex_date"].max()
            log.info("corp actions %s..%s: %d rows", lo, hi, upsert_corp_actions(ca, lo, hi))
    except Exception as ca_exc:
        log.warning("corp actions fetch failed: %s", ca_exc)

    from src.data.repository import upsert_slb_foreclosure
    from src.ingestion.slb_fetcher import parse_foreclosure
    d = end
    for _ in range(7):                       # latest published foreclosure file
        text = fetcher.fetch_foreclosure_text(d)
        if text:
            fc = parse_foreclosure(text)
            fc["seen_on"] = d
            log.info("SLB foreclosure %s: %d notices", d, upsert_slb_foreclosure(fc))
            break
        d -= timedelta(days=1)


def _fetch_index_valuation_window(days: int = 20) -> None:
    """Refresh P/E, P/B, DY, close and TRI (niftyindices history endpoint) plus India
    VIX for the last `days`. index_data already carries P/E from the snapshot CSV,
    but not the total-return index the valuation panel scores returns on."""
    from src.data.repository import upsert_index_valuation, upsert_india_vix
    from src.ingestion.index_valuation_fetcher import (VALUATION_INDICES,
                                                       IndexValuationFetcher)
    f = IndexValuationFetcher()
    end = date.today()
    start = end - timedelta(days=days)
    n = 0
    for name, label in VALUATION_INDICES.items():
        try:
            v = f.fetch_pepb(name, start, end)
            if v.empty:
                continue
            v = (v.merge(f.fetch_close(name, start, end), on="trade_date", how="left")
                  .merge(f.fetch_tri(name, start, end), on="trade_date", how="left"))
            v.insert(1, "index_name", label)
            n += upsert_index_valuation(v.drop_duplicates(["trade_date", "index_name"]))
        except Exception as exc:
            log.warning("index valuation %s: %s", name, exc)
    log.info("index valuation %s..%s: %d rows", start, end, n)
    try:
        log.info("India VIX: %d rows", upsert_india_vix(f.fetch_vix(start, end)))
    except Exception as exc:
        log.warning("India VIX fetch failed: %s", exc)
    # 10y G-sec is monthly and lags ~2-4 months at the source: once a week is plenty.
    if end.weekday() == 0:
        try:
            from src.data.repository import upsert_gsec_yield
            log.info("G-sec monthly: %d rows", upsert_gsec_yield(f.fetch_gsec_monthly()))
        except Exception as exc:
            log.warning("G-sec fetch failed: %s", exc)


def _repair_missing_sessions(
    client: NSEHttpClient,
    repo: MarketDataRepository,
    lookback_days: int = 15,
    max_repairs: int = 5,
) -> None:
    """Re-fetch trading sessions that were lost to a transient failure.

    run_daily_job walks back only until it finds ONE session it can process, then
    stops. That makes a failed day permanently orphaned: on 2026-09-17 the fetch
    died on a DuckDB lock held by the running dashboard, and the next morning's job
    fetched 18 Sep and never looked back. The session stayed missing from
    daily_data, index_data, fno_bhavcopy and fii_derivatives_stats until a human
    noticed that a date picker would not offer it, four days later.

    A session is deemed to have existed if ANY other NSE feed recorded it -- the
    deals feed kept its 216 rows for 17 Sep while every price table lost the day.
    """
    cutoff = date.today() - timedelta(days=lookback_days)
    rows = repo.query(
        """
        SELECT DISTINCT trade_date FROM (
            SELECT trade_date FROM index_data       WHERE trade_date >= ?
            UNION SELECT trade_date FROM fno_bhavcopy     WHERE trade_date >= ?
            UNION SELECT trade_date FROM bulk_block_deals WHERE trade_date >= ?
        ) ORDER BY trade_date
        """,
        [cutoff, cutoff, cutoff],
    )
    seen = [d.date() if hasattr(d, "date") else d for d in rows["trade_date"].tolist()]
    if not seen:
        return
    present = set(repo.get_dates_present(seen))
    holes = [d for d in seen if d not in present]
    if not holes:
        return

    log.warning("Session repair: %d session(s) missing from daily_data: %s",
                len(holes), [str(d) for d in holes])
    for d in holes[-max_repairs:]:
        status, n = fetch_one_date(d, client, repo)
        log.warning("Session repair %s: %s (%d rows)", d, status, n)


def run_daily_job(
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Try today's data; walk back up to _MAX_LOOKBACK_DAYS for the latest available."""
    from src.data.schema import initialize_schema

    initialize_schema()
    client = client or NSEHttpClient()
    repo = repo or get_repository()

    d = date.today()
    for _ in range(_MAX_LOOKBACK_DAYS):
        if d.weekday() >= 5:
            d -= timedelta(days=1)
            continue
        # Skip NSE request entirely if bhavcopy is already present (retry-safe)
        if d in repo.get_dates_present([d]):
            log.info("Daily job: bhavcopy already present for %s — skipping main fetch", d)
            break
        status, rows = fetch_one_date(d, client, repo)
        if status == "success":
            log.info("Daily job complete: %s (%d rows)", d, rows)
            break
        d -= timedelta(days=1)
    else:
        log.warning("Daily job: no data found in last %d days", _MAX_LOOKBACK_DAYS)

    # Repair orphaned sessions before anything else reads the data.
    try:
        _repair_missing_sessions(client, repo)
    except Exception as exc:
        log.warning("Session repair failed: %s", exc)

    # NOTE: Memory engine outcome update (update_outcomes) is intentionally NOT
    # called here. Orchestrator is ingestion layer and must not import analytics.
    # update_outcomes() is called from cmd_daily in src/cli.py after this returns.

    # FPI Capital Flow — NSDL publishes with 1-2 day lag, so fetch monthly to
    # catch all days in the current month including any lagged updates.
    try:
        result = fetch_fpi_monthly()
        if result["error"]:
            log.warning("FPI monthly fetch: %s", result["error"])
        else:
            log.info("FPI monthly fetch: %d rows for %d dates",
                     result["rows_inserted"], len(result["dates"]))
    except Exception as fpi_exc:
        log.warning("FPI fetch failed: %s", fpi_exc)

    # Bulk / block deals + short selling. Pulled as a 10-day range, not a single
    # day: NSE sometimes files a deal late, and the endpoint charges the same for
    # a range as for a day. Upserts delete-by-date, so a re-pull is not a duplicate.
    try:
        _fetch_deals_window(days=10)
    except Exception as deal_exc:
        log.warning("Bulk/block deal fetch failed: %s", deal_exc)

    # Securities Lending & Borrowing: fee bhavcopy + outstanding borrow per series.
    try:
        _fetch_slb_window(days=7)
    except Exception as slb_exc:
        log.warning("SLB fetch failed: %s", slb_exc)

    # Index P/E, P/B, DY + total-return index + VIX (Index P/E & P/B panel).
    try:
        _fetch_index_valuation_window(days=20)
    except Exception as iv_exc:
        log.warning("Index valuation fetch failed: %s", iv_exc)

    # Always run gap-fill: catches FAO/FII/Index lags regardless of bhavcopy status
    try:
        _fill_supplementary_gaps(client, repo, lookback_days=10)
    except Exception as e:
        log.warning("Supplementary gap-fill failed: %s", e)

    # Log health summary so the daily run log always shows data completeness
    try:
        from src.data.health import run_health_check
        h = run_health_check(lookback_days=10)
        if h.has_errors:
            for s in h.error_sources:
                log.warning("DATA PROBLEM: %s: %s. Fix: %s", s.label, s.problem, s.fix)
        else:
            log.info("Data health OK — all tables current through %s",
                     max((s.latest_date for s in h.sources.values() if s.latest_date), default="?"))
    except Exception as e:
        log.warning("Health check failed: %s", e)


def run_backfill(
    days: int = 60,
    skip_existing: bool = True,
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Backfill the last `days` trading days."""
    from src.data.schema import initialize_schema

    initialize_schema()
    client = client or NSEHttpClient()
    repo = repo or get_repository()

    target_dates = _weekdays_back(days)

    if skip_existing:
        existing = repo.get_dates_present(target_dates)
        to_fetch = [d for d in target_dates if d not in existing]
        log.info("Backfill: %d needed, %d already present", len(to_fetch), len(existing))
    else:
        to_fetch = target_dates

    for i, d in enumerate(sorted(to_fetch)):
        log.info("Backfill [%d/%d]: %s", i + 1, len(to_fetch), d)
        fetch_one_date(d, client, repo)
        time.sleep(1.0)

    log.info("Backfill complete: processed %d dates", len(to_fetch))


def run_index_backfill(
    days: int = 120,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Backfill NiftyIndices daily snapshots for the last `days` weekdays."""
    from src.data.schema import initialize_schema

    initialize_schema()
    repo = repo or get_repository()
    fetcher = IndexFetcher()
    target_dates = _weekdays_back(days)

    existing = repo.get_distinct_dates("index_data")
    to_fetch = [d for d in sorted(target_dates) if d not in existing]
    log.info("Index backfill: %d dates needed, %d already present",
             len(to_fetch), len(existing))

    for i, d in enumerate(to_fetch):
        log.info("Index backfill [%d/%d]: %s", i + 1, len(to_fetch), d)
        df = fetcher.fetch(d)
        if not df.empty:
            repo.upsert_index_data(df)
        time.sleep(0.5)

    log.info("Index backfill complete: %d dates processed", len(to_fetch))


def run_fao_backfill(
    days: int = 365,
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Backfill F&O participant-wise OI + Volume for the last `days` weekdays."""
    from src.data.schema import initialize_schema

    initialize_schema()
    client = client or NSEHttpClient()
    repo   = repo   or get_repository()

    target_dates = _weekdays_back(days)

    existing = repo.get_distinct_dates("fao_participant")
    to_fetch = [d for d in sorted(target_dates) if d not in existing]
    log.info("F&O backfill: %d dates needed, %d already present",
             len(to_fetch), len(existing))

    for i, d in enumerate(to_fetch):
        log.info("F&O backfill [%d/%d]: %s", i + 1, len(to_fetch), d)
        try:
            fao_df = FAOParticipantFetcher(client).fetch(d)
            if not fao_df.empty:
                repo.upsert_fao_data(fao_df)
                log.info("  [OK] %d rows inserted", len(fao_df))
            else:
                log.info("  [--] No data (holiday/weekend)")
        except Exception as exc:
            log.warning("  [!!] Failed: %s", exc)
        time.sleep(1.5)

    log.info("F&O backfill complete: %d dates processed", len(to_fetch))


def run_fii_stats_backfill(
    days: int = 365,
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Backfill FII Derivatives Statistics for the last `days` weekdays."""
    from src.data.schema import initialize_schema

    initialize_schema()
    client = client or NSEHttpClient()
    repo   = repo   or get_repository()

    target_dates = _weekdays_back(days)

    existing = repo.get_distinct_dates("fii_derivatives_stats")
    to_fetch = [d for d in sorted(target_dates) if d not in existing]
    log.info("FII Stats backfill: %d dates needed, %d already present",
             len(to_fetch), len(existing))

    for i, d in enumerate(to_fetch):
        log.info("FII Stats backfill [%d/%d]: %s", i + 1, len(to_fetch), d)
        try:
            df = FIIStatsFetcher(client).fetch(d)
            if not df.empty:
                repo.upsert_fii_stats(df)
                log.info("  [OK] %d rows inserted", len(df))
            else:
                log.info("  [--] No data (holiday/weekend)")
        except Exception as exc:
            log.warning("  [!!] Failed: %s", exc)
        time.sleep(1.5)

    log.info("FII Stats backfill complete: %d dates processed", len(to_fetch))


def run_fno_backfill(
    days: int = 7,
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
    include_today: bool = False,
) -> None:
    """
    Fetch F&O Bhavcopy for the last `days` trading days.

    NSE serves date-addressable UDiFF zips for the whole UDiFF era
    (2024-01-01 onwards, no rolling expiry), so `days` can be large — 620
    weekdays reaches the format start. Today's file falls back to the no-date
    API; every other date uses the dated UDiFF URL. Dates already present are
    skipped, so re-runs are cheap. Only gaps BEFORE 2024-01-01 need the manual
    fo*.zip import path — those pre-date the UDiFF format entirely.
    """
    from src.data.schema import initialize_schema

    initialize_schema()
    client = client or NSEHttpClient()
    repo   = repo   or get_repository()

    target_dates = _weekdays_back(days)
    # TODAY TOO, once NSE has published (it lands ~19:00). _weekdays_back starts at
    # yesterday, so a same-day file the 19:30 job refused was never retried that night:
    # 26 Oct 2026 NSE first served the F&O file without its November contracts (futures
    # OI 0.232x), the sanity gate rightly refused it, the full file was up within hours,
    # and nothing asked again -- every F&O reader, and that night's index predictions and
    # forward log, ran on 23 Oct until the next evening. The 23:30 run now retries it; the
    # gate still guards the write, and --rederive-recent rebuilds the day once it lands.
    now = datetime.now()
    if include_today and now.hour >= 18 and now.date() not in target_dates:
        target_dates = list(target_dates) + [now.date()]

    existing = repo.get_distinct_dates("fno_bhavcopy")
    to_fetch = [d for d in sorted(target_dates) if d not in existing]
    log.info("FNO backfill: %d dates needed, %d already present",
             len(to_fetch), len(existing))

    fetcher = FNOBhavCopyFetcher(client)
    for i, d in enumerate(to_fetch):
        log.info("FNO backfill [%d/%d]: %s", i + 1, len(to_fetch), d)
        try:
            df = fetcher.fetch(d)
            if not df.empty:
                actual_date = df["trade_date"].iloc[0]
                if pd.Timestamp(actual_date).date() != d:
                    # today's request falls back to NSE's no-date "latest" endpoint, which on
                    # a holiday night (or before publication) serves the PREVIOUS session --
                    # writing it would DELETE and re-insert a day that is already stored
                    log.info("  [--] %s not published; NSE served %s instead -- not written",
                             d, pd.Timestamp(actual_date).date())
                    time.sleep(1.0)
                    continue
                repo.upsert_fno_bhavcopy(df)
                log.info("  [OK] %d rows stored for %s", len(df), actual_date)
            else:
                log.info("  [--] No data (holiday, or before the UDiFF era)")
        except Exception as exc:
            log.warning("  [!!] Failed: %s", exc)
        time.sleep(1.0)

    log.info("FNO backfill complete: %d dates processed", len(to_fetch))


def seed_sectors(
    reload_only_overrides: bool = False,
    client: Optional[NSEHttpClient] = None,
    repo: Optional[MarketDataRepository] = None,
) -> None:
    """Fetch NSE index constituents and populate sector_master."""
    from src.data.schema import initialize_schema
    from src.ingestion.sector_fetcher import SectorFetcher
    from src.core.config import get_config, PROJECT_ROOT

    initialize_schema()
    repo = repo or get_repository()

    if not reload_only_overrides:
        client = client or NSEHttpClient()
        sector_df = SectorFetcher(client).fetch()

        if not sector_df.empty:
            # Tag symbols in daily_data but not in any index as "Others"
            traded = repo.query("SELECT DISTINCT symbol FROM daily_data")
            if not traded.empty:
                missing = set(traded["symbol"]) - set(sector_df["symbol"])
                if missing:
                    from datetime import datetime
                    others = pd.DataFrame({
                        "symbol":             list(missing),
                        "company_name":       "",
                        "sector":             "Others",
                        "industry":           "Others",
                        "market_cap_category": "",
                        "last_updated":       datetime.now(),
                    })
                    sector_df = pd.concat([sector_df, others], ignore_index=True)

            repo.upsert_sector_master(sector_df)
            log.info("Seeded %d sector records", len(sector_df))

    _apply_overrides(repo)

    # Recompute canonical sectors (+ refresh v_sector_master) for the full master
    # after seeding/overrides, so new or re-classified symbols get a canonical sector.
    try:
        from src.analytics.sector_taxonomy import populate_canonical_sectors
        n = populate_canonical_sectors()
        log.info("Canonical sectors recomputed for %d symbols", n)
    except Exception as exc:
        log.warning("Canonical sector recompute failed (non-fatal): %s", exc)


def _apply_overrides(repo: MarketDataRepository) -> None:
    from src.core.config import PROJECT_ROOT
    from datetime import datetime

    # Auto rows (scripts/auto_assign_sectors.py) are applied FIRST and manual rows
    # last, so a manual override always wins the upsert for the same symbol.
    manual_path = PROJECT_ROOT / "config" / "sector_overrides.csv"
    auto_path   = PROJECT_ROOT / "config" / "sector_auto.csv"
    frames = []
    manual_syms: set = set()
    if manual_path.exists():
        manual = pd.read_csv(manual_path, comment="#")
        manual_syms = set(manual["symbol"])
    if auto_path.exists():
        auto = pd.read_csv(auto_path, comment="#")
        frames.append(auto[~auto["symbol"].isin(manual_syms)])
    if manual_path.exists():
        frames.append(manual)
    if not frames:
        return
    try:
        overrides = pd.concat(frames, ignore_index=True)
        overrides.columns = [c.strip() for c in overrides.columns]
        if overrides.empty or "symbol" not in overrides.columns:
            return
        # NaN is truthy, so `ov.get("category", "") or ""` below would keep a NaN
        overrides = overrides.drop_duplicates("symbol", keep="last").fillna("")

        # Fetch existing rows so we don't wipe company_name / market_cap_category
        existing = repo.query(
            "SELECT symbol, company_name, market_cap_category FROM sector_master"
        ).set_index("symbol")

        rows = []
        now = datetime.now()
        for _, ov in overrides.iterrows():
            sym = ov["symbol"]
            ex = existing.loc[sym] if sym in existing.index else None
            rows.append({
                "symbol":              sym,
                "company_name":        (ex["company_name"]        if ex is not None else "") or "",
                "sector":              ov.get("sector",   "") or "",
                "industry":            ov.get("industry", "") or "",
                "category":            ov.get("category", "") or "",
                "market_cap_category": (ex["market_cap_category"] if ex is not None else "") or "",
                "last_updated":        now,
            })

        repo.upsert_sector_master(pd.DataFrame(rows))
        log.info("Applied %d sector overrides", len(rows))
    except Exception as exc:
        log.error("Failed to apply overrides: %s", exc)
