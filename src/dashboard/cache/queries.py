"""
Streamlit-cached wrappers for every analytics query the dashboard makes.

All views import from here — never from src.analytics directly.
TTL = 300 s (5 min): data only changes when a new daily fetch completes.
Using lazy imports inside each function keeps app startup fast.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

_TTL = 300  # seconds

# Walk-forward BACKTESTS over closed history. These are deterministic in their
# arguments and only move when a new session lands, so a 5-minute TTL bought
# nothing and cost a full recompute every time one expired. Measured 2026-08-16
# on 2026-08-14 data: cached_rotation_clock_accuracy is 8.2s per window and the
# Rotation Clock panel calls it three times (1W/2W/1M) = 24.6s of that panel's
# 29.6s. cached_signal_backtest already sat at 3600 for exactly this reason;
# this just names the policy instead of repeating the literal.
#
# DO NOT add persist="disk" here. It looks like the obvious next win, since the
# worst cost is the first view in a fresh process and this dashboard is
# restarted often. But Streamlit's LocalDiskCacheStorageManager.check_context
# downgrades that combination to a log line and DROPS the TTL:
#
#   "The cached function '%s' has a TTL that will be ignored.
#    Persistent cached functions currently don't support TTL."
#
# A disk-persisted backtest would then never expire, and a corrected session
# would keep serving pre-correction numbers until someone manually deleted
# .streamlit/cache. Given this project's history of silently stale displayed
# values, an hour of recompute is much the cheaper failure.
_TTL_BACKTEST = 3600  # seconds


@st.cache_data(ttl=_TTL)
def cached_sector_master_performance(
    trade_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_aggregator import get_sector_master_performance
    return get_sector_master_performance(trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_subsector_master_performance(
    trade_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_aggregator import get_subsector_master_performance
    return get_subsector_master_performance(trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_subsector_stocks_performance(
    trade_date: date, sector: str, industry: str, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_aggregator import get_subsector_stocks_performance
    return get_subsector_stocks_performance(trade_date, sector, industry, min_turnover_lacs)


@st.cache_data(ttl=1800)  # 30 min — stock list rarely changes
def cached_all_stocks() -> pd.DataFrame:
    from src.analytics.sector_aggregator import get_all_stocks
    return get_all_stocks()


@st.cache_data(ttl=1800)
def cached_stock_close_prices(symbols: tuple, trade_date: date) -> dict:
    from src.analytics.sector_aggregator import get_stock_close_prices
    return get_stock_close_prices(symbols, trade_date)


@st.cache_data(ttl=_TTL)
def cached_search_stocks(
    trade_date: date, query: str, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_aggregator import search_stocks_performance
    return search_stocks_performance(trade_date, query, min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_sector_rotation(trade_date: date, min_turnover_lacs: float) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_rotation
    return get_sector_rotation(trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_market_regime(trade_date: date) -> dict:
    """
    Market regime computed from Nifty50 EMAs + VIX + FII flow + HMM state.
    Returns a dict with: regime, score, signals, invest_label, invest_caption,
    avoid_label, avoid_caption — all consumed by _render_smart_money().
    """
    from src.analytics.sector_rotation import get_market_regime
    return get_market_regime(trade_date)


@st.cache_data(ttl=_TTL)
def cached_sector_rotation_history(
    sector: str, trade_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_rotation_history
    return get_sector_rotation_history(sector, trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_sector_stocks_rotation(
    sector: str, trade_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_stocks_rotation
    return get_sector_stocks_rotation(sector, trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_price_action(
    trade_date: date, lookback_days: int = 60, min_turnover_lacs: float = 1.0
) -> pd.DataFrame:
    """Per-stock price-action character (trend efficiency + candle anatomy)."""
    from src.analytics.price_action import get_price_action
    return get_price_action(trade_date, lookback_days=lookback_days,
                            min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_forward_tilt(trade_date: date, min_turnover_lacs: float = 1.0,
                        horizon_days: int = 10):
    """
    Forward sector tilt + regime meta. Returns (DataFrame, dict).

    `horizon_days` scales the RS lookbacks with the forward window; 10 is the
    validated 1-2wk build and is bit-identical to the previous behaviour.
    """
    from src.analytics.sector_forward_tilt import get_forward_tilt
    return get_forward_tilt(trade_date, min_turnover_lacs=min_turnover_lacs,
                            horizon_days=horizon_days)


@st.cache_data(ttl=_TTL)
def cached_tilt_replay(as_of: date, horizon_days: int = 10,
                       min_turnover_lacs: float = 1.0, today: date | None = None) -> dict:
    """Replay the tilt as of a past date and score what followed. See module docstring."""
    from src.analytics.sector_forward_tilt import get_tilt_replay
    return get_tilt_replay(as_of, horizon_days=horizon_days,
                           min_turnover_lacs=min_turnover_lacs, today=today)


@st.cache_data(ttl=_TTL)
def cached_operator_footprint(trade_date: date, min_notional_cr: float = 5.0) -> dict:
    """Unusual single-stock F&O positioning. DESCRIPTIVE - no measured forward edge."""
    from src.analytics.operator_footprint import get_operator_footprint
    return get_operator_footprint(trade_date, min_notional_cr=min_notional_cr)


@st.cache_data(ttl=_TTL)
def cached_clock_replay(as_of: date, window: int = 5,
                        min_turnover_lacs: float = 1.0,
                        today: date | None = None) -> dict:
    """Replay the Rotation Clock as of a past date and score what followed."""
    from src.analytics.sector_rotation import get_clock_replay
    return get_clock_replay(as_of, window_trading_days=window,
                            min_turnover_lacs=min_turnover_lacs, today=today)


@st.cache_data(ttl=_TTL)
def cached_clock_stock_detail(sector: str, trade_date: date, min_turnover_lacs: float = 1.0,
                              lookback_days: int = 10, short_days: int = 0):
    """
    Stocks inside a Rotation-Clock sector, ranked by delivery-vs-own-normal.

    `lookback_days` MUST be the Clock's selected Analysis Period (5/10/22/65).
    It is part of the cache key, so each window caches separately.
    """
    from src.analytics.sector_rotation import get_clock_stock_detail
    return get_clock_stock_detail(sector, trade_date, min_turnover_lacs,
                                  lookback_days=lookback_days,
                                  short_days=short_days or None)


@st.cache_data(ttl=_TTL)
def cached_sector_month_map(trade_date: date):
    """Sector x month seasonality grid + meta. DESCRIPTIVE — see module docstring."""
    from src.analytics.sector_seasonality import get_sector_month_map
    return get_sector_month_map(trade_date)


@st.cache_data(ttl=_TTL)
def cached_month_suggestion(trade_date: date, top_k: int = 4) -> dict:
    """Causal (walk-forward) sector suggestion for the month about to start."""
    from src.analytics.sector_seasonality import get_next_month_suggestion
    return get_next_month_suggestion(trade_date, top_k=top_k)


@st.cache_data(ttl=_TTL)
def cached_seasonality_record(trade_date: date, top_k: int = 3, lens: str = "dcm",
                              mode: str = "month", since: str | None = None) -> dict:
    """
    Walk-forward track record of the seasonality rule.

    `mode="persistence"` is the CONTROL (ranks sectors ignoring the calendar
    month). It must be displayed next to `mode="month"`, because on DCM buckets
    the control reproduces ~96% of the seasonal rule's return — the difference
    between the two is the only genuinely seasonal part.
    """
    from src.analytics.sector_seasonality import get_seasonality_track_record
    return get_seasonality_track_record(trade_date, top_k=top_k, lens=lens,
                                        mode=mode, since=since)


@st.cache_data(ttl=_TTL)
def cached_sector_defensive(trade_date: date, min_turnover_lacs: float = 1.0) -> pd.DataFrame:
    """Per-sector defensive metrics (beta, down/up-capture, RS). DESCRIPTIVE context only."""
    from src.analytics.sector_defensive import get_sector_defensive_metrics
    return get_sector_defensive_metrics(trade_date, min_turnover_lacs=min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_market_breadth(trade_date: date) -> dict:
    """Large-cap breadth + 200-DMA regime NOWCAST (situational context, not a forecast)."""
    from src.analytics.sector_forward_tilt import get_market_breadth
    return get_market_breadth(trade_date)


@st.cache_data(ttl=_TTL)
def cached_nifty_breakout(trade_date: date) -> dict:
    """Nifty 20d-high breakout state (HELD vs FAILED) — sharpest 8yr signal, context flag."""
    from src.analytics.sector_forward_tilt import get_nifty_breakout
    return get_nifty_breakout(trade_date)


@st.cache_data(ttl=_TTL)
def cached_mtf_trend(trade_date: date) -> dict:
    """Multi-timeframe Nifty trend (swing/short/long/vlong) + entry posture — 'is trend changing?'"""
    from src.analytics.sector_forward_tilt import get_mtf_trend
    return get_mtf_trend(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fao_latest(trade_date: date, data_type: str) -> pd.DataFrame:
    from src.analytics.fao_participants import get_fao_latest
    return get_fao_latest(trade_date, data_type=data_type)


@st.cache_data(ttl=_TTL)
def cached_fao_daily(trade_date: date, lookback_days: int, data_type: str) -> pd.DataFrame:
    from src.analytics.fao_participants import get_fao_daily
    return get_fao_daily(trade_date, lookback_days=lookback_days, data_type=data_type)


@st.cache_data(ttl=_TTL)
def cached_fao_cumulative(
    trade_date: date, start_date: date, data_type: str
) -> pd.DataFrame:
    from src.analytics.fao_participants import get_fao_cumulative
    return get_fao_cumulative(trade_date, start_date=start_date, data_type=data_type)


@st.cache_data(ttl=1800)
def cached_fao_available_dates() -> list:
    from src.analytics.fao_participants import get_fao_available_dates
    return get_fao_available_dates()


@st.cache_data(ttl=_TTL)
def cached_index_snapshot(trade_date: date) -> pd.DataFrame:
    from src.analytics.index_momentum import get_index_snapshot
    return get_index_snapshot(trade_date)


@st.cache_data(ttl=_TTL)
def cached_index_history(index_name: str, trade_date: date, lookback_days: int = 120) -> pd.DataFrame:
    from src.analytics.index_momentum import get_index_history
    return get_index_history(index_name, trade_date, lookback_days)


@st.cache_data(ttl=_TTL)
def cached_index_heatmap(trade_date: date) -> pd.DataFrame:
    from src.analytics.index_momentum import get_index_heatmap
    return get_index_heatmap(trade_date)


@st.cache_data(ttl=_TTL)
def cached_market_intelligence(trade_date: date):
    from src.analytics.market_intelligence import get_market_intelligence
    return get_market_intelligence(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fii_stats_latest(trade_date: date) -> pd.DataFrame:
    from src.analytics.fii_stats import get_fii_stats_latest
    return get_fii_stats_latest(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fii_stats_history(trade_date: date, lookback_days: int = 90) -> pd.DataFrame:
    from src.analytics.fii_stats import get_fii_stats_history
    return get_fii_stats_history(trade_date, lookback_days=lookback_days)


@st.cache_data(ttl=_TTL)
def cached_fno_summary(trade_date: date) -> dict:
    from src.analytics.fno_activity import get_fno_summary_stats
    return get_fno_summary_stats(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fno_expiry_calendar(trade_date: date) -> pd.DataFrame:
    from src.analytics.fno_activity import get_expiry_calendar
    return get_expiry_calendar(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fno_index_expiry_oi(trade_date: date, symbol: str) -> pd.DataFrame:
    from src.analytics.fno_activity import get_index_expiry_oi
    return get_index_expiry_oi(trade_date, symbol)


@st.cache_data(ttl=_TTL)
def cached_index_futures_rollover(trade_date: date, symbol: str) -> pd.DataFrame:
    from src.analytics.fno_activity import get_index_futures_rollover
    return get_index_futures_rollover(trade_date, symbol)


@st.cache_data(ttl=_TTL)
def cached_fno_stock_leaders(trade_date: date, top_n: int = 25) -> pd.DataFrame:
    from src.analytics.fno_activity import get_stock_oi_leaders
    return get_stock_oi_leaders(trade_date, top_n)


@st.cache_data(ttl=_TTL)
def cached_fno_index_symbols(trade_date: date) -> list:
    from src.analytics.fno_activity import get_index_symbols_active
    return get_index_symbols_active(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fno_dates_available() -> list:
    from src.analytics.fno_activity import get_fno_dates_available
    return get_fno_dates_available()


@st.cache_data(ttl=_TTL)
def cached_fno_expiry_oi_history(symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
    from src.analytics.fno_activity import get_expiry_oi_history
    return get_expiry_oi_history(symbol, from_date, to_date)


@st.cache_data(ttl=_TTL)
def cached_available_dates(limit: int = 500) -> list:
    from src.analytics.base import get_available_dates
    return get_available_dates(limit=limit)


@st.cache_data(ttl=_TTL)
def cached_fno_expiry_breakdown(trade_date: date) -> pd.DataFrame:
    """Per-symbol near/next/far futures OI change % and options PCR for all 3 expiries."""
    from src.analytics.fno_stocks import get_fno_expiry_breakdown_by_symbol
    return get_fno_expiry_breakdown_by_symbol(trade_date)


@st.cache_data(ttl=_TTL)
def cached_fno_composite_signals(trade_date: date, min_fut_oi: int = 50_000) -> pd.DataFrame:
    from src.analytics.fno_signals import get_fno_composite_signals
    return get_fno_composite_signals(trade_date, min_fut_oi=min_fut_oi)


@st.cache_data(ttl=_TTL)
def cached_stock_monthly_expiries(trade_date: date) -> list:
    from src.analytics.fno_expiry import get_stock_monthly_expiries
    return get_stock_monthly_expiries(trade_date)


@st.cache_data(ttl=_TTL)
def cached_stock_expiry_matrix(trade_date: date, min_fut_oi: int = 50_000) -> pd.DataFrame:
    from src.analytics.fno_expiry import get_stock_expiry_matrix
    return get_stock_expiry_matrix(trade_date, min_fut_oi=min_fut_oi)


@st.cache_data(ttl=_TTL)
def cached_index_full_structure(trade_date: date, symbol: str) -> pd.DataFrame:
    from src.analytics.fno_expiry import get_index_full_structure
    return get_index_full_structure(trade_date, symbol)


@st.cache_data(ttl=_TTL)
def cached_futures_universe(trade_date: date) -> dict:
    from src.analytics.futures_board import get_futures_universe
    return get_futures_universe(trade_date)


@st.cache_data(ttl=_TTL, max_entries=60)
def cached_futures_board(trade_date: date, symbol: str) -> dict:
    from src.analytics.futures_board import get_futures_board
    return get_futures_board(trade_date, symbol)


@st.cache_resource(max_entries=1, show_spinner="Reading every futures month since 2022 "
                   "(first view after a new F&O file: about 25 seconds)…")
def cached_stance_panel(latest: date):
    """One panel per newest F&O file, shared by every session and symbol (not copied per call)."""
    from src.analytics.futures_stance import get_panel
    return get_panel(latest)


@st.cache_resource(max_entries=1)
def cached_renames(latest: date) -> dict:
    """{old symbol: name the stance panel files it under} (TATAMOTORS -> TMPV, ZOMATO -> ETERNAL ...).
    The panel merges a renamed company into one series under its LATEST name, while the bhavcopy, the
    pickers and the options tables use the name in force that day: on a past date the two differ."""
    from src.analytics.futures_stance import _raw
    try:
        return dict(_raw(latest).attrs.get("renames") or {})
    except Exception:                                                  # noqa: BLE001 - no map: names as given
        return {}


def panel_symbol(symbol: str, latest: date) -> str:
    return cached_renames(latest).get(symbol, symbol)


@st.cache_data(ttl=_TTL)
def cached_fut_symbols_on(trade_date: date) -> frozenset:
    """Stock futures symbols in the file on `trade_date`, as the file spells them that day."""
    from src.data.repository import query_dataframe
    d = query_dataframe("SELECT DISTINCT symbol FROM fno_bhavcopy WHERE trade_date = ? AND instrument = 'FUTSTK'",
                        [trade_date])
    return frozenset(d["symbol"]) if len(d) else frozenset()


def symbol_on(symbol: str, trade_date: date, latest: date) -> str:
    """The name the file used on `trade_date` for the panel's `symbol` (TMPV on 16 Jun 2025 -> TATAMOTORS)."""
    on = cached_fut_symbols_on(trade_date)
    if symbol in on or not on:
        return symbol
    olds = [o for o, n in cached_renames(latest).items() if n == symbol and o in on]
    return olds[0] if olds else symbol


@st.cache_data(ttl=_TTL, max_entries=60)
def cached_stance_board(trade_date: date, symbol: str, latest: date) -> pd.DataFrame:
    from src.analytics import futures_stance as fs
    symbol = panel_symbol(symbol, latest)          # a past date's name (TATAMOTORS) read from TMPV's series
    p = cached_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame()
    model, n = cached_stance_model(trade_date, latest)
    out = fs.board(p, symbol, trade_date, model)
    return out.assign(press_n=n) if len(out) else out


@st.cache_resource(max_entries=1)
def cached_lean_frame(latest: date):
    """The last-5-sessions read for every symbol and session, built once per newest F&O file."""
    from src.analytics import futures_stance as fs
    p = cached_stance_panel(latest)
    return fs.lean_frame(p) if p is not None and not p.empty else None


@st.cache_resource(max_entries=1)
def cached_lean_wide(latest: date):
    """(session x stock tables, their 5-session frame the percentage is fitted on) for the F&O sectors' next 1-2 days."""
    from src.analytics import basket_lean as bl, cash_lean as cl
    wd = bl.wide(cached_lean_frame(latest), _futures_cash(latest))
    return wd, cl.frame(wd["ret"]) if wd else None


@st.cache_data(ttl=_TTL, max_entries=60)
def cached_lean_row(trade_date: date, symbol: str, latest: date) -> dict | None:
    """The symbol's last-5-sessions read on `trade_date`, and what followed the same pattern before."""
    from src.analytics import futures_stance as fs
    lf = cached_lean_frame(latest)
    if lf is None:
        return None
    symbol = panel_symbol(symbol, latest)
    r = lf[(lf["symbol"] == symbol) & (lf["trade_date"] == pd.Timestamp(trade_date))]
    if r.empty:
        return None
    r = r.iloc[0].to_dict()
    r["up"], r["n"] = fs.lean_odds(lf, trade_date, r["inst"], r["q5"], r["rel"])
    r["up_all"], _ = fs.lean_odds(lf, trade_date, r["inst"], None, None)
    r["t"], r["days"] = fs.lean_test(lf, trade_date, r["inst"], r["q5"], r["rel"])
    r["press"] = fs.lean_press(r, cached_lean_model(trade_date, r["inst"], latest))
    return r


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_lean_model(trade_date: date, inst: str, latest: date):
    """How long the 5-session word lasts: fitted on outcomes known by `trade_date` only."""
    from src.analytics import futures_stance as fs
    lf = cached_lean_frame(latest)
    return fs.lean_model(lf, trade_date, inst) if lf is not None else None


@st.cache_data(ttl=_TTL, max_entries=30)
def cached_stance_model(trade_date: date, latest: date):
    from src.analytics import futures_stance as fs
    return fs.pressure_model(cached_stance_panel(latest), trade_date)


@st.cache_data(ttl=_TTL)
def cached_fno_latest() -> date | None:
    from src.analytics.futures_stance import file_stamp, latest_session
    d = latest_session()
    if d is not None:
        _seen("fno", d, file_stamp(d))
    return d


# What is kept per date and built from the cash file / the F&O file. All of it is dropped the moment either file's stamp
# is found changed for the same date -- by whoever reads the stamp first, so nothing built from the old file can be
# saved under the new stamp (the finished-day results below keep it for hours).
_BUILT_FROM = {
    "cash": ("cached_sector_stance_panel", "cached_delivery_frames", "cached_cash_lean", "cached_lean_wide",
             "cached_sub_stance_model", "cached_delivery_model", "cached_sector_stance_board", "cached_sub_stance_board"),
    "fno": ("cached_stance_panel", "cached_renames", "cached_lean_frame", "cached_lean_wide", "cached_turns_frame",
            "cached_turn_events", "cached_turn_counts", "cached_stance_model", "cached_lean_model"),
}
_STAMPS: dict = {}


def _seen(kind: str, day: date, stamp: str) -> str:
    old = _STAMPS.get((kind, day))
    _STAMPS[(kind, day)] = stamp
    if old not in (None, stamp):
        for n in _BUILT_FROM[kind]:
            globals()[n].clear()
    return stamp


@st.cache_data(ttl=_TTL, max_entries=30)
def cached_futures_sessions(trade_date: date, symbol: str) -> dict:
    """Per-stock futures money, session by session, for the ranked-sessions box."""
    from src.analytics.futures_blocks import get_session_flows
    return get_session_flows(trade_date, symbol)


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_stock_futures_scan(trade_date: date) -> pd.DataFrame:
    from src.analytics.futures_board import get_stock_futures_scan
    return get_stock_futures_scan(trade_date)


@st.cache_data(ttl=_TTL)
def cached_option_universe(trade_date: date) -> dict:
    from src.analytics.options_board import get_option_universe
    return get_option_universe(trade_date)


@st.cache_data(ttl=_TTL)
def cached_option_expiry_table(trade_date: date, symbol: str, instrument: str) -> pd.DataFrame:
    from src.analytics.options_board import get_expiry_table
    return get_expiry_table(trade_date, symbol, instrument)


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_options_board(trade_date: date, symbol: str, expiry: date, gap: float | None) -> dict:
    from src.analytics.options_board import get_board
    return get_board(trade_date, symbol, expiry, gap)


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_options_stance(trade_date: date, symbol: str, inst: str = "OPTIDX") -> pd.DataFrame:
    """Expiry-by-expiry rows for one index or stock; each contract read from the same cached
    board the page draws, so the table and the board below it agree."""
    from src.analytics.options_stance import contract_table
    return contract_table(trade_date, symbol, inst,
                          get_board=lambda d, s, e: cached_options_board(d, s, e, None),
                          et=cached_option_expiry_table(trade_date, symbol, inst))


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_options_tenure(trade_date: date, symbol: str) -> dict:
    """How long each index options word has stood, and its chance of standing 2 more sessions."""
    from src.analytics.options_stance import options_tenure
    return options_tenure(trade_date, symbol, cached_options_stance(trade_date, symbol, "OPTIDX"),
                          get_board=lambda d, s, e: cached_options_board(d, s, e, None))


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_index_levels(trade_date: date, symbol: str, lot, lots: dict) -> dict:
    """Support | resistance per month row (index futures build + options open interest by strike)."""
    from src.analytics.index_levels import get_levels
    return get_levels(trade_date, symbol, lot, lots)


@st.cache_data(ttl=_TTL, max_entries=20, show_spinner=False)
def cached_index_weekly(trade_date: date, symbol: str, lot, latest: date, weeks: int) -> dict:
    """One index week by week (price + open interest, option trades, and what each is made of) and its main trend."""
    from src.analytics.index_weekly import get_index_weekly
    return get_index_weekly(trade_date, symbol, cached_stance_panel(latest), lot, weeks)


@st.cache_data(ttl=_TTL, max_entries=2)
def cached_options_lean_frame(inst: str) -> pd.DataFrame:
    """Past 'next 1-2 days' reads with outcomes (built by scripts/study_options_stance.py lean)."""
    from src.analytics.options_stance import lean_file
    f = lean_file(inst)
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_options_lean(trade_date: date, symbol: str, inst: str) -> dict:
    """The 'next 1-2 days' row: the whole book's last 5 sessions and what followed that pattern."""
    from src.analytics.options_stance import lean_applies, lean_read
    if not lean_applies(cached_option_expiry_table(trade_date, symbol, inst)):
        return {}
    return lean_read(trade_date, symbol, inst, cached_options_stance(trade_date, symbol, inst),
                     lf=cached_options_lean_frame(inst))


@st.cache_data(ttl=_TTL)
def cached_stage_yards(trade_date: date, symbol: str, inst: str, kind: str, lefts: tuple,
                       gap: float | None) -> dict:
    """Yardsticks for every sessions-to-expiry the ranked list needs (one query)."""
    from src.analytics.options_board import stage_yards
    return stage_yards(symbol, inst, trade_date, kind, list(lefts), gap)


@st.cache_data(ttl=_TTL)
def cached_stock_option_scan(trade_date: date) -> pd.DataFrame:
    from src.analytics.options_board import get_stock_option_scan
    return get_stock_option_scan(trade_date)


@st.cache_data(ttl=_TTL)
def cached_options_chain(
    trade_date: date, symbol: str, expiry_date: date, instrument: str = "OPTSTK"
) -> pd.DataFrame:
    from src.analytics.fno_expiry import get_options_chain
    return get_options_chain(trade_date, symbol, expiry_date, instrument)


@st.cache_data(ttl=_TTL)
def cached_index_options_chain(
    trade_date: date, symbol: str, expiry_date: date, n_strikes: int = 15
) -> pd.DataFrame:
    from src.analytics.fno_expiry import get_index_options_chain
    return get_index_options_chain(trade_date, symbol, expiry_date, n_strikes)


@st.cache_data(ttl=_TTL)
def cached_sector_rotation_timeframe(
    trade_date: date, window_trading_days: int, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_rotation_timeframe
    return get_sector_rotation_timeframe(trade_date, window_trading_days, min_turnover_lacs)


@st.cache_data(ttl=_TTL_BACKTEST)
def cached_rotation_clock_backtest(
    trade_date: date, window_trading_days: int, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_rotation_clock_backtest
    return get_rotation_clock_backtest(trade_date, window_trading_days, min_turnover_lacs)


@st.cache_data(ttl=_TTL_BACKTEST)
def cached_signal_backtest(
    end_date: date,
    backtest_days: int = 60,
    threshold_pct: float = 0.25,
):
    from src.analytics.signal_backtest import run_signal_backtest
    return run_signal_backtest(end_date, backtest_days=backtest_days, threshold_pct=threshold_pct)


@st.cache_data(ttl=_TTL)
def cached_sector_rotation_custom_range(
    from_date: date, to_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_rotation_custom_range
    return get_sector_rotation_custom_range(from_date, to_date, min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_sector_rs_custom_range(
    from_date: date, to_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_rs_custom_range
    return get_sector_rs_custom_range(from_date, to_date, min_turnover_lacs)


@st.cache_data(ttl=_TTL)
def cached_sector_stocks_custom_range(
    sector: str, from_date: date, to_date: date, min_turnover_lacs: float
) -> pd.DataFrame:
    from src.analytics.sector_rotation import get_sector_stocks_custom_range
    return get_sector_stocks_custom_range(sector, from_date, to_date, min_turnover_lacs)


# ── FPI Capital Flow ─────────────────────────────────────────────────────────

@st.cache_data(ttl=1800)
def cached_fpi_available_dates() -> list:
    from src.analytics.fpi_flows import get_fpi_available_dates
    return get_fpi_available_dates()


@st.cache_data(ttl=1800)
def cached_fpi_date_range() -> tuple:
    from src.analytics.fpi_flows import get_fpi_date_range
    return get_fpi_date_range()


@st.cache_data(ttl=_TTL)
def cached_fpi_summary(as_of_date: date, lookback_days: int = 180) -> pd.DataFrame:
    from src.analytics.fpi_flows import get_fpi_summary
    return get_fpi_summary(as_of_date, lookback_days)


@st.cache_data(ttl=_TTL)
def cached_fpi_category_breakdown(as_of_date: date, lookback_days: int = 15) -> pd.DataFrame:
    from src.analytics.fpi_flows import get_fpi_category_breakdown
    return get_fpi_category_breakdown(as_of_date, lookback_days)


@st.cache_data(ttl=_TTL)
def cached_fpi_risk_appetite(as_of_date: date, lookback_days: int = 90) -> pd.DataFrame:
    from src.analytics.fpi_flows import get_fpi_risk_appetite
    return get_fpi_risk_appetite(as_of_date, lookback_days)


@st.cache_data(ttl=_TTL)
def cached_fpi_15d_outlook(as_of_date: date) -> dict:
    from src.analytics.fpi_flows import get_fpi_15d_outlook
    return get_fpi_15d_outlook(as_of_date)


# ── Index Prediction ──────────────────────────────────────────────────────────

@st.cache_data(ttl=_TTL)
def cached_market_context(trade_date: date):
    """
    Shared market context for a trade date — the heaviest single piece of the
    prediction pipeline (VIX, FAO/FII flows, constituents, breadth). Cached once
    per date and reused across all indices AND across the Index Prediction and
    Prediction Memory pages, so switching index / page never rebuilds it.
    """
    from src.analytics.index_prediction import _build_market_context
    return _build_market_context(trade_date)


@st.cache_data(ttl=_TTL)
def cached_index_predictions(trade_date: date) -> list:
    # persist=False: read-only display path — daily logging is done by cmd_daily,
    # so the dashboard never needs to take a prediction_log write lock on render.
    from src.analytics.index_prediction import get_index_predictions
    return get_index_predictions(
        trade_date, persist=False, market_ctx=cached_market_context(trade_date),
    )


@st.cache_data(ttl=_TTL)
def cached_index_prediction_one(trade_date: date, fno_symbol: str):
    """Single-index prediction — for views that display one index at a time."""
    from src.analytics.index_prediction import get_index_prediction_for
    return get_index_prediction_for(
        trade_date, fno_symbol, persist=False, market_ctx=cached_market_context(trade_date),
    )


# ── Sector Signal Backtest ────────────────────────────────────────────────────

@st.cache_data(ttl=_TTL)
def cached_sector_signal_log(
    as_of_date: date, min_turnover_lacs: float, lookback_dates: int = 30
) -> pd.DataFrame:
    from src.analytics.sector_signal_backtest import get_sector_signal_log
    return get_sector_signal_log(as_of_date, min_turnover_lacs, lookback_dates)


@st.cache_data(ttl=_TTL)
def cached_sector_accuracy_summary(
    as_of_date: date, min_turnover_lacs: float, lookback_dates: int = 60
) -> dict:
    from src.analytics.sector_signal_backtest import get_sector_accuracy_summary
    return get_sector_accuracy_summary(as_of_date, min_turnover_lacs, lookback_dates)


# ── Sector Rotation Memory Engine ────────────────────────────────────────────

@st.cache_data(ttl=_TTL)
def cached_sector_memory_context(
    as_of_date:     date,
    sector:         str,
    signal:         str,
    regime_label:   str,
    dv_ratio:       float,
    z_pct:          float,
    rs_1w:          "float | None",
    ema20_above:    bool,
    ema_cross_bull: "bool | None",
    vix:            "float | None",
    fii_5d_cr:      "float | None",
    hmm_state:      "str | None",
    pcr:            "float | None",
):
    """
    Historical outcome statistics for (sector, signal, market-regime conditions).
    Returns a SectorMemoryContext dataclass from sector_memory.py.
    All arguments are hashable so Streamlit can cache the result for 5 minutes.
    """
    from src.analytics.sector_memory import get_sector_memory_context
    return get_sector_memory_context(
        as_of_date     = as_of_date,
        sector         = sector,
        signal         = signal,
        regime_label   = regime_label,
        dv_ratio       = dv_ratio,
        z_pct          = z_pct,
        rs_1w          = rs_1w,
        ema20_above    = ema20_above,
        ema_cross_bull = ema_cross_bull,
        vix            = vix,
        fii_5d_cr      = fii_5d_cr,
        hmm_state      = hmm_state,
        pcr            = pcr,
    )


@st.cache_data(ttl=_TTL_BACKTEST)
def cached_rotation_clock_accuracy(selected_date: date, window: int, min_turnover: float):
    """Multi-period (walk-forward) rotation-clock hit-rate + per-phase forward edge."""
    from src.analytics.sector_rotation import get_rotation_clock_accuracy
    try:
        return get_rotation_clock_accuracy(selected_date, window, 40, min_turnover)
    except Exception:
        return {}


@st.cache_data(ttl=_TTL)
def cached_market_scenario(selected_date: date):
    """7-scenario market classification + recommended ranking factor + playbook."""
    from src.analytics.sector_scenario import classify_scenario
    return classify_scenario(selected_date)


@st.cache_data(ttl=_TTL)
def cached_sector_overlay(selected_date: date, min_turnover: float):
    """
    get_sector_rotation() sharpened by the memory overlay.

    Adds adj_score / conviction / memory_edge / expected_rs_2w / mem_episodes /
    mem_basis and re-sorts by adj_score. The ~39 per-sector memory lookups run
    once per 5-minute cache window. Falls back to the plain rotation frame on any
    error so the page never hard-fails on the memory layer.
    """
    from src.analytics.sector_rotation import get_sector_rotation, get_market_regime
    from src.analytics.sector_memory import apply_memory_overlay
    rot = get_sector_rotation(selected_date, min_turnover_lacs=min_turnover)
    if rot is None or rot.empty:
        return rot
    try:
        regime = get_market_regime(selected_date)
        return apply_memory_overlay(rot, selected_date, regime)
    except Exception:
        return rot


@st.cache_data(ttl=_TTL)
def cached_next_month_context(as_of: date) -> dict:
    """Conditions monitor for the next 1-4 weeks — base rates + FII positioning
    state. NOT a forecast; see src/analytics/market_context.py.

    Deliberately NOT named cached_market_context: that name is already taken
    above and feeds Index Prediction. Appending a second definition would have
    shadowed it and silently handed Index Prediction the wrong payload.
    """
    from src.analytics.market_context import get_market_context
    return get_market_context(as_of)


@st.cache_data(ttl=_TTL)
def cached_analogues(as_of: date, mode: str = "price") -> dict:
    """Past setups resembling `as_of` and what followed. Descriptive — the
    analogue vote tested null/inverted; see src/analytics/market_context.py.

    `mode`: "price" (price structure, 2013+) or "price+fii" (adds FII
    positioning, 2018+). Neither beats the base rate; see the module note."""
    from src.analytics.market_context import get_analogues
    return get_analogues(as_of, mode=mode)


@st.cache_data(ttl=_TTL)
def cached_fii_only_view(as_of: date) -> dict:
    """FII-only market read. Carries its own measured track record — see
    src/analytics/fii_only.py before treating the stance as a forecast."""
    from src.analytics.fii_only import get_fii_only_view
    return get_fii_only_view(as_of)


@st.cache_data(ttl=_TTL)
def cached_fii_actions(as_of: date) -> dict:
    """What FIIs did per leg — buildup/unwinding/covering, read not inferred."""
    from src.analytics.fii_only import get_fii_actions
    return get_fii_actions(as_of)


@st.cache_data(ttl=_TTL)
def cached_fii_footprint(as_of: date, symbol: str = "NIFTY") -> dict:
    """FII size in the index book + market-wide option walls + rollover."""
    from src.analytics.fii_only import get_fii_footprint
    return get_fii_footprint(as_of, symbol)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_fii_price_map(as_of: date, zone: int) -> dict:
    """Where the index can go given FII positioning — sigma scales, FII shapes."""
    from src.analytics.fii_only import get_fii_price_map
    return get_fii_price_map(as_of, zone)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_index_level(as_of: date, index_name: str = "Nifty 50") -> dict:
    """Closing level of an index as of a date, for the page header.

    Resolves `trade_date <= as_of` rather than requiring an exact match, so a
    weekend, a holiday or a future date lands on the last real session instead
    of rendering a blank header — but the resolved date is returned so the
    caller can say WHICH session it is showing. A header that silently prints
    Friday's close under a Sunday date is the kind of quiet lie this page
    exists to avoid.

    The day change comes from NSE's own `prev_close`, NOT from the previous row
    in `index_data`. Those two disagree on 16 of 3,304 Nifty sessions (2014-09
    to 2024-03) because this table has session holes; differencing against the
    previous stored row would silently report a multi-day move as a one-day
    change on exactly those dates.
    """
    from src.data.repository import query_dataframe
    df = query_dataframe(
        """SELECT trade_date, close_val, prev_close
           FROM index_data
           WHERE index_name = ? AND trade_date <= ?
           ORDER BY trade_date DESC
           LIMIT 2""", [index_name, as_of])
    if df.empty or df["close_val"].iloc[0] is None:
        return {"ok": False}
    close = float(df["close_val"].iloc[0])
    data_date = df["trade_date"].iloc[0]
    if hasattr(data_date, "date"):
        data_date = data_date.date()
    prev = df["prev_close"].iloc[0]
    prev = float(prev) if prev is not None and float(prev) > 0 else None
    gap = None
    if prev is not None and len(df) > 1 and df["close_val"].iloc[1] is not None:
        # prev_close not matching the previous stored row means a session is
        # missing from our history; the change is still right, the history is not
        gap = abs(prev - float(df["close_val"].iloc[1])) > 0.5
    return {"ok": True, "index": index_name, "close": close, "prev": prev,
            "chg": (close - prev) if prev else None,
            "pct": ((close / prev - 1) * 100.0) if prev else None,
            "data_date": data_date, "stale": data_date != as_of, "gap": bool(gap)}


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fii_hedge_read(as_of: date) -> dict:
    """Hedge-or-bet classification: futures short leg crossed with the cash tape."""
    from src.analytics.fii_only import get_fii_hedge_read
    return get_fii_hedge_read(as_of)


# ── Index & Large Cap (weight-bucket decomposition) ──────────────────────────

@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_index_largecap(trade_date: date, fno_symbol: str = "NIFTY"):
    from src.analytics.index_largecap import get_index_largecap
    return get_index_largecap(trade_date, fno_symbol)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_concentration_trend(fno_symbol: str = "NIFTY", years: int = 5,
                               as_of: date | None = None) -> pd.DataFrame:
    from src.analytics.index_largecap import get_concentration_trend
    return get_concentration_trend(fno_symbol, years, as_of)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_state_base_rates(fno_symbol: str = "NIFTY", years: int = 5,
                            as_of: date | None = None) -> pd.DataFrame:
    from src.analytics.index_largecap import get_state_base_rates
    return get_state_base_rates(fno_symbol, years, as_of)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_flow_analogues(trade_date: date, fno_symbol: str = "NIFTY",
                          k: int = 25) -> dict:
    from src.analytics.index_largecap import get_flow_analogues
    return get_flow_analogues(trade_date, fno_symbol, k)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_bucket_analogues(trade_date: date, fno_symbol: str = "NIFTY",
                            k: int = 25) -> dict:
    from src.analytics.index_largecap import get_bucket_analogues
    return get_bucket_analogues(trade_date, fno_symbol, k)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_ilc_calendar() -> dict:
    """Every session the Index & Large Cap date picker may land on."""
    from src.analytics.index_largecap import get_session_calendar
    return get_session_calendar()


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_realised_forward(trade_date: date, fno_symbol: str = "NIFTY") -> dict:
    """Hindsight: what the index did after `trade_date`. Short TTL on purpose --
    the answer for a recent session changes as the next sessions arrive."""
    from src.analytics.index_largecap import get_realised_forward
    return get_realised_forward(trade_date, fno_symbol)


# ── Commodity vs Index ────────────────────────────────────────────────────────
@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_commodity_state(trade_date: date, commodity: str, index: str):
    from src.analytics.commodity_index import get_commodity_state
    return get_commodity_state(trade_date, commodity, index)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_commodity_episodes(trade_date: date, commodity: str, index: str,
                              kind: str, n: int, thr: float, k: int):
    from src.analytics.commodity_index import get_pattern_episodes
    return get_pattern_episodes(trade_date, commodity, index, kind, n=n, thr=thr, k=k)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_commodity_yearly(trade_date: date, commodity: str, index: str,
                            up_thr: float) -> pd.DataFrame:
    from src.analytics.commodity_index import get_yearly_link
    return get_yearly_link(trade_date, commodity, index, up_thr)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_commodity_index_link(trade_date: date, commodity: str) -> pd.DataFrame:
    from src.analytics.commodity_index import get_index_link
    return get_index_link(trade_date, commodity)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_commodity_paths(trade_date: date, commodity: str, index: str,
                           sessions: int) -> pd.DataFrame:
    from src.analytics.commodity_index import get_rebased_paths
    return get_rebased_paths(trade_date, commodity, index, sessions)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_sector_matrix(trade_date: date, years: float, sector_only: bool) -> dict:
    from src.analytics.commodity_index import get_sector_matrix
    return get_sector_matrix(trade_date, years, sector_only)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_month_ahead(trade_date: date, commodity: str) -> dict:
    from src.analytics.commodity_index import get_month_ahead
    return get_month_ahead(trade_date, commodity)


# ── Index P/E & P/B (valuation) ───────────────────────────────────────────────
@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_valuation_features(index_name: str, as_of: date):
    from src.analytics.index_valuation import add_features, load_valuation
    return add_features(load_valuation(index_name, as_of))


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_valuation_board(as_of: date) -> pd.DataFrame:
    from src.analytics.index_valuation import current_board
    return current_board(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_valuation_study():
    from src.analytics.index_valuation import study_summary
    return study_summary()


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_valuation_indices() -> list[str]:
    from src.analytics.index_valuation import index_names
    return index_names()


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_valuation_catalog() -> pd.DataFrame:
    from src.analytics.index_valuation import index_catalog
    return index_catalog()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_positioning_cycle(as_of: date) -> dict:
    """Participant positioning percentiles + what each state meant at past swing turns."""
    from src.analytics.positioning_cycle import get_positioning_cycle
    return get_positioning_cycle(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_actions(as_of: date) -> dict:
    """What each F&O participant did on the latest session <= as_of, and whether it was a monthly expiry."""
    from src.analytics.big_players import get_player_actions
    return get_player_actions(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_stance(as_of: date) -> dict:
    """FII / Pro / Client / DII: stance over one expiry cycle, how long it has stood, chance it lasts."""
    from src.analytics.player_stance import get_player_stance
    return get_player_stance(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_weekly(as_of: date, weeks: int) -> dict:
    """Each player's position week by week and day by day, and whether its main trend is building or being undone.
    Weeks run from one Nifty expiry to the next; options = contracts traded outside expiry evenings, the reason = against their usual week. Expiry days and contracts that only expired get no side.
    Each net change is split into traded and expired (player_traded.py)."""
    from src.analytics.player_weekly import get_player_weekly
    return get_player_weekly(as_of, weeks)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_legs(as_of: date) -> dict:
    """The parts of each player's position: longs / shorts, calls and puts bought / sold, all history."""
    from src.analytics.player_legs import get_player_legs
    return get_player_legs(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_replay(d0: date, day: date) -> dict:
    """Back date: what became of each player's label (one expiry cycle) shown on d0, and what Nifty did, up to `day`."""
    from src.analytics.player_replay import get_player_replay
    return get_player_replay(d0, day)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_scenario_playbook(as_of: date) -> dict:
    """Every past session classified by FII 5-session flow x Nifty direction, with outcomes."""
    from src.analytics.big_players import get_scenario_playbook
    return get_scenario_playbook(as_of)


@st.cache_data(ttl=_TTL, show_spinner=False)
def cached_player_history(as_of: date, player: str) -> dict:
    """One participant's last year of positioning."""
    from src.analytics.big_players import get_player_history
    return get_player_history(as_of, player)


# ── Sector stance board (Sector Performance page) ─────────────────────────────────────────────
@st.cache_data(ttl=_TTL)
def cached_sector_stance_latest() -> date | None:
    """Newest cash session. The tables built from it are kept per date, so when the same day's data has changed since
    (NSE's delivery file is loaded after the prices, a backfill) they are dropped here and built again."""
    from src.analytics.sector_stance import file_stamp, latest_session
    d = latest_session()
    if d is not None:
        _seen("cash", d, file_stamp(d))
    return d


@st.cache_resource(max_entries=1, show_spinner="Building every sector and subsector's price from its stocks "
                   "since 2018 (first view after a new cash file: about 40 seconds)…")
def cached_sector_stance_panel(latest: date):
    """(sector panel, stock frame, subsector panel), one per newest cash file, shared (not copied)."""
    from src.analytics.sector_stance import get_panel
    return get_panel(latest)


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_sector_stance_board(trade_date: date, latest: date) -> pd.DataFrame:
    """The stance table on `trade_date`, pressure fitted only on outcomes known by then."""
    from src.analytics import sector_stance as sst
    p, s, _ = cached_sector_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame()
    model, n = sst.pressure_model(p, trade_date)
    out = sst.board(p, s, trade_date, model)
    return out.assign(press_n=n) if len(out) else out


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_sub_stance_model(trade_date: date, latest: date):
    from src.analytics import sector_stance as sst
    _, _, sp = cached_sector_stance_panel(latest)
    if sp is None or sp.empty:
        return None, 0
    return sst.pressure_model(sp, trade_date, min_n=sst.SUB_MIN_FIT_NAMES)


@st.cache_data(ttl=_TTL, max_entries=80)
def cached_sub_stance_board(trade_date: date, sector: str, latest: date) -> pd.DataFrame:
    """One sector's subsectors on `trade_date`, same table, their own pressure fit."""
    from src.analytics import sector_stance as sst
    _, s, sp = cached_sector_stance_panel(latest)
    if sp is None or sp.empty:
        return pd.DataFrame()
    model, _ = cached_sub_stance_model(trade_date, latest)
    return sst.board(sp, s, trade_date, model, level="sub", parent=sector, min_n=sst.SUB_MIN_NAMES)


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_sector_stance_replay(d0: date, d1: date, latest: date) -> pd.DataFrame:
    """What each sector did after the board of `d0`, up to `d1`."""
    from src.analytics import sector_stance as sst
    p, _, _ = cached_sector_stance_panel(latest)
    said = cached_sector_stance_board(d0, latest)
    if p is None or p.empty or said.empty:
        return pd.DataFrame()
    return sst.replay(p, d0, d1, said)


@st.cache_data(ttl=_TTL, max_entries=120)
def cached_stock_stance_board(trade_date: date, sector: str, sub: str, latest: date) -> tuple:
    """One subsector's stocks on `trade_date`: (board, stocks idle this session). Pressure from the
    subsector model (measured to carry to single stocks, study section 7)."""
    from src.analytics import sector_stance as sst
    p, s, sp = cached_sector_stance_panel(latest)
    if s is None or s.empty:
        return pd.DataFrame(), []
    model, _ = cached_sub_stance_model(trade_date, latest)
    return sst.stock_board(s, p, trade_date, model, sector, sub)


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_stock_search(trade_date: date, latest: date) -> pd.DataFrame:
    """Search list for the Sector Performance board: every stock mapped to a sector that printed in
    the 21 sessions up to `trade_date` -- symbol (index), company, sector, sub, last (its last print)."""
    from src.analytics import sector_stance as sst
    from src.data.repository import query_dataframe
    _, s, _ = cached_sector_stance_panel(latest)
    if s is None or s.empty:
        return pd.DataFrame()
    d = pd.Timestamp(trade_date)
    i0 = s.loc[s["trade_date"] <= d, "i"].max()
    w = s[(s["i"] > i0 - sst.MOM_N) & (s["i"] <= i0)]
    w = w.assign(symbol=w["symbol"].astype(str), sector=w["sector"].astype(str), sub=w["sub"].astype(str))
    out = w.sort_values("i").groupby("symbol").agg(sector=("sector", "last"), sub=("sub", "last"),
                                                   last=("trade_date", "max"))
    try:
        nm = query_dataframe("SELECT symbol, ANY_VALUE(company_name) company FROM v_sector_master GROUP BY 1", [])
        out = out.join(nm.set_index("symbol")["company"])
    except Exception:                                                  # noqa: BLE001 - symbols alone still search
        out["company"] = ""
    out["company"] = out["company"].fillna("").astype(str).str.strip()
    return out.sort_index()


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_stock_close(trade_date: date) -> pd.Series:
    """Each stock's last EQ close on or before `trade_date` (within 40 days), keyed by today's ticker
    (a renamed stock's old-name prints count) -- the Sector Performance 'Price up to' filter."""
    from src.analytics import sector_stance as sst
    from src.data.repository import query_dataframe
    d = pd.Timestamp(trade_date)
    px = query_dataframe(
        """SELECT symbol, trade_date, close_price c FROM daily_data
           WHERE series = 'EQ' AND trade_date BETWEEN ? AND ?""",
        [(d - pd.Timedelta(days=40)).date(), d.date()])
    if px.empty:
        return pd.Series(dtype="float64")
    names = sst._names()
    px["symbol"] = px["symbol"].astype(str).map(lambda s: names.get(s, s))
    px["c"] = pd.to_numeric(px["c"], errors="coerce")
    px = px.dropna(subset=["c"]).sort_values(["symbol", "trade_date"])
    return px.groupby("symbol")["c"].last().astype("float64")


@st.cache_data(ttl=_TTL, max_entries=20, show_spinner=False)
def cached_stock_list(kind: str, trade_date: date) -> tuple:
    """(names on the 'F&O' / 'Nifty 500' list on `trade_date` or None, note) -- Sector Performance 'Stocks shown'."""
    from src.analytics.stock_lists import members
    return members(kind, trade_date)


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_sub_stance_replay(d0: date, d1: date, sector: str, latest: date) -> pd.DataFrame:
    """Back date: what each subsector of `sector`, as the board read it on d0, did up to d1."""
    from src.analytics import sector_stance as sst
    _, _, sp = cached_sector_stance_panel(latest)
    said = cached_sub_stance_board(d0, sector, latest)
    if sp is None or sp.empty or said is None or said.empty:
        return pd.DataFrame()
    return sst.replay(sp, said["trade_date"].iloc[0], d1, said)


@st.cache_data(ttl=_TTL, max_entries=80)
def cached_stock_stance_then(d0: date, d1: date, sector: str, sub: str, latest: date) -> tuple:
    """Back date: one subsector's stocks as read on d0, with what each did up to d1."""
    from src.analytics import sector_stance as sst
    p, s, _ = cached_sector_stance_panel(latest)
    if s is None or s.empty:
        return pd.DataFrame(), []
    model, _ = cached_sub_stance_model(d0, latest)
    return sst.stock_board_then(s, p, d0, d1, model, sector, sub)


@st.cache_resource(max_entries=1, show_spinner=False)
def cached_cash_lean(latest: date) -> dict:
    """{"sector" / "sub": (5-session tables, baskets the percentage may learn from)} per newest cash file."""
    from src.analytics import cash_lean as cl, sector_stance as sst
    p, _, sp = cached_sector_stance_panel(latest)
    out = {}
    for lv, a, m in (("sector", p, sst.MIN_NAMES), ("sub", sp, sst.SUB_MIN_FIT_NAMES)):
        a = a[["trade_date", "sector", "ret1", "n"]].assign(sector=a["sector"].astype(str))
        w = a.pivot(index="trade_date", columns="sector", values=["ret1", "n"])
        out[lv] = (cl.frame(w["ret1"]), w["n"] >= m)
    return out


@st.cache_data(ttl=_TTL, max_entries=120, show_spinner=False)
def cached_cash_next(trade_date: date, latest: date, level: str, sector: str = "", sub: str = "") -> dict:
    """Sector Performance's 'Next 1-2 days': {row key: cash_lean read}. Subsectors and stocks take the subsector
    fit, as Pressure does; stocks are one subsector's (`sector`, `sub`), on their own adjusted returns."""
    from src.analytics import cash_lean as cl
    f, ok = cached_cash_lean(latest)["sector" if level == "sector" else "sub"]
    c = cl.model(f, trade_date, ok)
    if level == "stock":
        s = cached_sector_stance_panel(latest)[1]
        s = s.loc[(s["sector"] == sector) & (s["sub"] == sub), ["symbol", "trade_date", "r"]]
        if s.empty:
            return {}
        # on the market's sessions, so a suspended stock's old returns do not count as its last five
        f = cl.frame(s.assign(symbol=s["symbol"].astype(str)).pivot(index="trade_date", columns="symbol", values="r")
                     .reindex(f["side"].index))
    return cl.reads(f, trade_date, c)


@st.cache_data(ttl=_TTL, max_entries=20, show_spinner=False)
def cached_nifty_sector_weights(trade_date: date, latest: date) -> dict:
    """{sector: weight % in Nifty 50} on that day: NSE's stock weights (index_weights) under the page's sectors."""
    from src.analytics import index_stance as xs, index_weights as iw, sector_stance as sst
    mem = tuple(dict.fromkeys(x for b in xs.basket(trade_date, "NIFTY").get("buckets", {}).values() for x in b))
    w, _ = iw.weights_on("NIFTY", trade_date, mem)
    s = cached_sector_stance_panel(latest)[1].drop_duplicates("symbol", keep="last")
    sec = dict(zip(s["symbol"].astype(str), s["sector"].astype(str)))
    names = sst._names() if any(x not in sec for x in w) else {}
    out: dict = {}
    for x, v in w.items():
        k = sec.get(x) or sec.get(names.get(x, x))
        if k:
            out[k] = out.get(k, 0.0) + v
    return out


@st.cache_resource(max_entries=1, show_spinner=False)
def cached_delivery_frames(latest: date) -> dict:
    """{"sector" / "sub": delivery_stance frame, "x": every stock's daily figure, "teach": {"sector" / "sub" / "stock":
    the readings its percentage may learn from}} per newest cash file."""
    from src.analytics import delivery_stance as ds, sector_stance as sst
    p, s, sp = cached_sector_stance_panel(latest)
    fr = ds.frames(s)
    out = {"x": fr["x"], "teach": {"stock": fr["stock"]}}
    for lv, a, m in (("sector", p, sst.MIN_NAMES), ("sub", sp, sst.SUB_MIN_FIT_NAMES)):
        a = a[["trade_date", "sector", "n"]].assign(sector=a["sector"].astype(str))
        out[lv] = fr[lv]
        out["teach"][lv] = ds.teach(fr[lv], a.pivot(index="trade_date", columns="sector", values="n") >= m)
    return out


@st.cache_data(ttl=_TTL, max_entries=60, show_spinner=False)
def cached_delivery_model(trade_date: date, latest: date, level: str):
    from src.analytics import delivery_stance as ds
    return ds.model(cached_delivery_frames(latest)["teach"][level], trade_date)


@st.cache_data(ttl=_TTL, max_entries=120, show_spinner=False)
def cached_delivery_stance(trade_date: date, latest: date, level: str, sector: str = "", sub: str = "") -> dict:
    """Sector Performance's 'Delivery stance': {row key: delivery_stance read}. Stocks are one
    subsector's (`sector`, `sub`)."""
    from src.analytics import delivery_stance as ds
    f = cached_delivery_frames(latest)["sector" if level == "sector" else "sub"]
    c = cached_delivery_model(trade_date, latest, level)
    if level == "stock":
        s = cached_sector_stance_panel(latest)[1]
        s = s.loc[(s["sector"] == sector) & (s["sub"] == sub), ["symbol", "trade_date", "r", "turn", "deliv_per"]]
        if s.empty:
            return {}
        f = ds.stock_frame(s, f["side"].index)
    return ds.reads(f, trade_date, c)


@st.cache_data(ttl=_TTL, max_entries=80, show_spinner=False)
def cached_delivery_lists(trade_date: date, latest: date, lists: tuple, stocks: bool = False) -> dict:
    """Delivery stance of Index Performance's rows. `lists` = ((row key, ((symbol, weight), ...)), ...): the bucket's
    own members and weights. `stocks` = each list is one stock: read with the stocks' fit, else the sectors'."""
    from src.analytics import delivery_stance as ds, sector_stance as sst
    x = cached_delivery_frames(latest)["x"]
    gone = any(s not in x.columns for _, mem in lists for s, _ in mem)
    names = sst._names() if gone else {}                  # a renamed company's current name; seconds the first time
    b = pd.DataFrame({k: ds.fixed_basket(x, {s if s in x.columns else names.get(s, s): w for s, w in mem})
                      for k, mem in lists}, index=x.index)
    return ds.reads(ds.frame(b), trade_date, cached_delivery_model(trade_date, latest, "stock" if stocks else "sector")) \
        if len(b.columns) else {}


# End-of-day reads of one past or present session: they do not change unless a file is loaded again, and the
# options one takes ~30 s. `stamp` (both files' identity, itself re-read every 5 minutes) is in the key.
_TTL_EOD = 6 * 3600


@st.cache_data(ttl=_TTL, max_entries=4, show_spinner=False)
def cached_sector_fno_stamp(latest: date, fno_latest: date) -> str:
    from src.analytics import futures_stance as fs, sector_stance as sst
    return f"{_seen('cash', latest, sst.file_stamp(latest))}|{_seen('fno', fno_latest, fs.file_stamp(fno_latest))}"


@st.cache_data(ttl=_TTL_EOD, max_entries=8, show_spinner=False)
def cached_sector_fno(trade_date: date, latest: date, fno_latest: date, stamp: str) -> dict:
    """Sector Performance's futures blocks on `trade_date`: {"sector": {name: read}, "sub": {(sector, sub):
    read}, "stock": {(symbol, slot): (stance, expiry)}, "press": {(symbol, slot): pressure},
    "exp": {slot: expiry}, "fut": {symbol: name in the
    futures panel}, "lost": F&O stocks the sector file does not hold}. {} = no F&O rows that day."""
    from src.analytics import sector_fno as sf
    from src.analytics.sector_stance import _names
    p, (_, s, _) = cached_stance_panel(fno_latest), cached_sector_stance_panel(latest)
    if p is None or p.empty or s is None or s.empty:
        return {}
    names = _names()
    rows = sf.month_rows(p[p["inst"].astype(str) == "FUTSTK"], trade_date, names)
    if rows.empty:
        return {}
    held = set(s.loc[s["trade_date"] == pd.Timestamp(trade_date), "symbol"].astype(str))
    lost = sorted(set(rows["fut"][~rows["symbol"].isin(held)]))
    rows = rows[rows["symbol"].isin(held)]
    if rows.empty:
        return {}
    # pressure = the F&O sectors tab's: the futures board's model, on each row's own basket or the stock's own month
    from src.analytics.fno_turns import pressures
    model, _ = cached_stance_model(trade_date, fno_latest)
    page = dict(zip(rows["fut"], rows["symbol"]))
    pr = pressures(p, trade_date, model, list(page))
    return {**{lv: sf.board(p, trade_date, sf.groups(s, trade_date, lv), s, names, model) for lv in ("sector", "sub")},
            "press": {(page[str(r.symbol)], sl): float(v) for r in pr.itertuples()
                      for sl, v in (("near", r.p_near), ("next", r.p_next)) if pd.notna(v)},
            "stock": {(r.symbol, r.slot): (r.stance, r.expiry) for r in rows.itertuples()},
            "cover": sf.covered(sf.groups(s, trade_date, "sector"), rows.loc[rows["slot"] == "near", "symbol"]),
            "exp": {k: g["expiry"].mode().iloc[0] for k, g in rows.groupby("slot")},
            "fut": dict(zip(rows["symbol"], rows["fut"])), "lost": lost}


@st.cache_data(ttl=_TTL_EOD, max_entries=8, show_spinner=False)
def cached_sector_fno_options(trade_date: date, fno_latest: date, symbols: tuple, expiries: tuple, stamp: str) -> dict:
    """'Positions say' of these stocks and months, under the panel's (latest) names. The files use the name in
    force that day (TATAMOTORS before TMPV), so it is asked under that one. Nothing at all read for a month
    still open is a failed read: raised, so it is not kept for six hours."""
    from src.analytics.options_stance import positions_batch
    was = {symbol_on(s, trade_date, fno_latest): s for s in symbols}
    got = positions_batch(trade_date, {o: list(expiries) for o in was}, "OPTSTK")
    if not got and any(e > trade_date for e in expiries):
        raise LookupError("no stock option read")
    return {(was[o], e): v for (o, e), v in got.items()}


# ── Index Performance: the index's buckets on the futures stance rule ─────────────────────
def _futures_cash(latest: date):
    """The F&O stocks' cash returns, for the sessions before a basket member had futures."""
    from src.analytics.futures_stance import get_cash
    return get_cash(latest)


@st.cache_data(ttl=_TTL, max_entries=30)
def cached_index_buckets(trade_date: date, latest: date, symbol: str = "NIFTY", split: str = "size") -> pd.DataFrame:
    """One row per bucket x month (near, next) on `trade_date`, plus the equal-weight 'All' basket.
    split="owner": Bank Nifty's Private banks / PSU banks instead."""
    from src.analytics import index_stance as xs
    p = cached_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame()
    model, _ = cached_stance_model(trade_date, latest)
    return xs.bucket_board(p, trade_date, model, symbol, split, cash=_futures_cash(latest))


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_sector_overview(trade_date: date, latest: date) -> tuple:
    """F&O sectors: (one row per sector x month for its equal-weight 'All k' basket, with `code`;
    {code: sector_index.meta}). A sector that cannot be read has a meta with 'error' and no rows."""
    from src.analytics import index_stance as xs
    from src.analytics import sector_index as si
    metas = {c: si.meta(c, trade_date) for c in si.SECTORS}
    p = cached_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame(), metas
    model, _ = cached_stance_model(trade_date, latest)
    out = []
    for c, m in metas.items():
        if not m.get("buckets"):
            continue
        b = xs.bucket_board(p, trade_date, model, c, only_all=True, cash=_futures_cash(latest))
        if len(b):
            out.append(b.assign(code=c))
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), metas


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_sector_next(trade_date: date, latest: date) -> dict:
    """F&O sectors: {code: next 1-2 days read} on the same 'All k' basket and weights as cached_sector_overview."""
    from src.analytics import basket_lean as bl, cash_lean as cl
    from src.analytics import sector_index as si
    (wd, f), baskets = cached_lean_wide(latest), {}
    if wd is None:
        return {}
    for c in si.SECTORS:
        m = si.meta(c, trade_date)
        a = si.all_label(m) if m.get("buckets") else None
        mem = (m.get("buckets") or {}).get(a, ())
        if mem:
            baskets[c] = (m.get("cap") or {}).get(a) or dict.fromkeys(mem, 1.0)
    return bl.reads(wd, baskets, trade_date, cl.model(f, trade_date))


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_index_members(trade_date: date, latest: date, bucket: str, symbol: str = "NIFTY") -> pd.DataFrame:
    """The bucket's member stocks, near and next month each, as the futures board reads them."""
    from src.analytics import index_stance as xs
    p = cached_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame()
    model, _ = cached_stance_model(trade_date, latest)
    mem = xs.members(trade_date, bucket, symbol)
    return xs.member_board(p, trade_date, model, mem) if mem else pd.DataFrame()


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_index_buckets_then(d0: date, d1: date, latest: date, symbol: str = "NIFTY",
                              split: str = "size") -> pd.DataFrame:
    """The bucket board on a back date, with what each row did up to d1 (same basket as d0)."""
    from src.analytics import index_stance as xs
    said = cached_index_buckets(d0, latest, symbol, split)
    if said is None or said.empty:
        return pd.DataFrame()
    rep = xs.bucket_replay(cached_stance_panel(latest), said, d0, d1, symbol, _futures_cash(latest))
    return said.merge(rep, on=["bucket", "slot"], how="left")


@st.cache_data(ttl=_TTL, max_entries=20)
def cached_index_members_then(d0: date, d1: date, latest: date, bucket: str, symbol: str = "NIFTY") -> pd.DataFrame:
    """Member stocks on a back date, with each month's 10-session check and move up to d1."""
    from src.analytics import index_stance as xs
    p = cached_stance_panel(latest)
    if p is None or p.empty:
        return pd.DataFrame()
    model, _ = cached_stance_model(d0, latest)
    mem = xs.members(d0, bucket, symbol)
    return xs.member_board_then(p, d0, d1, model, mem) if mem else pd.DataFrame()


@st.cache_data(ttl=_TTL, max_entries=40, show_spinner=False)
def cached_positions(trade_date: date, want: tuple, inst: str = "OPTSTK") -> dict:
    """Options 'Positions say' for many stock-months at once: want = ((symbol, (expiry, ...)), ...).
    {(symbol, expiry): {...}}; equals the Options Analysis table's word (options_stance.positions_batch)."""
    from src.analytics.options_stance import positions_batch
    return positions_batch(trade_date, {s: list(es) for s, es in want}, inst)


# A finished day never changes, and 4 years of weeks take up to a minute: kept for hours, not the usual 5 minutes. A
# file loaded again changes the stamp, so a corrected day is read afresh.
def _bucket_stamp(latest: date) -> str:
    return cached_sector_fno_stamp(cached_sector_stance_latest() or latest, latest)


def cached_bucket_weekly(trade_date: date, latest: date, symbol: str, bucket: str, split: str, weeks: int) -> dict:
    return _bucket_weekly(trade_date, latest, symbol, bucket, split, weeks, _bucket_stamp(latest))


def cached_bucket_readings(days: tuple, latest: date, symbol: str, bucket: str, split: str) -> dict:
    return _bucket_readings(days, latest, symbol, bucket, split, _bucket_stamp(latest))


def cached_bucket_positions(days: tuple, latest: date, symbol: str, bucket: str) -> dict:
    return _bucket_positions(days, latest, symbol, bucket, _bucket_stamp(latest))


@st.cache_data(ttl=_TTL_EOD, max_entries=24, show_spinner=False)
def _bucket_weekly(trade_date: date, latest: date, symbol: str, bucket: str, split: str, weeks: int, stamp: str) -> dict:
    """One bucket's last weeks: each week's closing reading and its price move (bucket_weekly.get_bucket_weekly)."""
    from src.analytics.bucket_weekly import get_bucket_weekly
    return get_bucket_weekly(trade_date, symbol, bucket, split, cached_stance_panel(latest), _futures_cash(latest), weeks)


@st.cache_data(ttl=_TTL_EOD, max_entries=60, show_spinner=False)
def _bucket_readings(days: tuple, latest: date, symbol: str, bucket: str, split: str, stamp: str) -> dict:
    """The bucket's reading at the close of each of `days` (one week's sessions)."""
    from src.analytics.bucket_weekly import readings
    return readings(cached_stance_panel(latest), _futures_cash(latest), days, symbol, bucket, split)


@st.cache_data(ttl=_TTL_EOD, max_entries=240, show_spinner=False)      # small dicts; 19 quarters x 3 buckets an index
def _bucket_positions(days: tuple, latest: date, symbol: str, bucket: str, stamp: str) -> dict:
    """{day: {(member, expiry): options 'Positions say'}} for a SIZE bucket's members of each day, near and next month.
    The All and owner rows put these together, so every stock is read once. Filed under the panel's names."""
    from src.analytics.bucket_weekly import basket_on
    from src.analytics.options_stance import positions_days
    p, renamed = cached_stance_panel(latest), set(cached_renames(latest).values())
    p = p[p["trade_date"].isin(pd.to_datetime(list(days))) & p["slot"].isin(["near", "next"])]
    want, back = {}, {}
    for d in days:
        mem, _ = basket_on(d, symbol, bucket)
        x = p[(p["trade_date"] == pd.Timestamp(d)) & p["symbol"].isin(mem)]
        es = sorted({pd.Timestamp(e).date() for e in x["expiry"].dropna()})
        back[d] = {(symbol_on(s, d, latest) if s in renamed else s): s for s in mem}    # that day's file name -> panel name
        want[d] = {o: es for o in back[d]}
    got = positions_days(want, counts=False)
    return {d: {(back[d][o], e): r for (o, e), r in got.get(d, {}).items()} for d in days}


# Sector Performance's Weeks box (sector_weekly.py). Same keeping rule as the buckets': by the files' stamp.
def _sector_stamp(latest: date) -> str:
    fl = cached_fno_latest()
    return cached_sector_fno_stamp(latest, fl) if fl else str(cached_sector_stance_latest())


def cached_sector_weeks(trade_date: date, latest: date, sector: str, sub: str, weeks: int) -> dict:
    """{"weeks": newest first, "ret": {day: move}} of a sector (`sub` = "") or subsector."""
    return _sector_weeks(trade_date, latest, sector, sub, weeks, _sector_stamp(latest))


def cached_sector_readings(days: tuple, latest: date, sector: str, sub: str) -> dict:
    """{day: the page's row on that day, without its options}."""
    return _sector_readings(days, latest, sector, sub, _sector_stamp(latest))


def cached_sector_positions(days: tuple, latest: date, sector: str, sub: str) -> dict:
    """{day: {(stock, expiry): options 'Positions say'}} of the row's stocks, near and next month."""
    return _sector_positions(days, latest, sector, sub, _sector_stamp(latest))


def _sector_cut(latest: date, sector: str, sub: str) -> tuple:
    from src.analytics.sector_weekly import key_of
    p, s, sp = cached_sector_stance_panel(latest)
    p = sp if sub else p
    s = s[(s["sector"] == sector) & (s["sub"] == sub)] if sub else s[s["sector"] == sector]
    return p[p["sector"] == key_of(sector, sub)], s


@st.cache_data(ttl=_TTL_EOD, max_entries=2, show_spinner=False)
def _settle_days(fno_latest: date, stamp: str) -> set:
    from src.analytics.sector_weekly import settled
    p = cached_stance_panel(fno_latest)
    return settled(p[p["inst"].astype(str) == "FUTSTK"])


@st.cache_data(ttl=_TTL_EOD, max_entries=60, show_spinner=False)
def _sector_weeks(trade_date: date, latest: date, sector: str, sub: str, weeks: int, stamp: str) -> dict:
    """One row's weeks, Nifty expiry to expiry (sector_weekly.weeks), and each day's price move."""
    from src.analytics import sector_weekly as sw
    fl = cached_fno_latest()
    rows, ret = sw.weeks(_sector_cut(latest, sector, sub)[0], trade_date, weeks, _settle_days(fl, stamp) if fl else set())
    return {"weeks": rows, "ret": ret}


@st.cache_data(ttl=_TTL_EOD, max_entries=120, show_spinner=False)
def _sector_fits(days: tuple, latest: date, level: str, stamp: str) -> dict:
    """That day's percentage fits: one set for every sector, one for every subsector."""
    from src.analytics import sector_weekly as sw
    p, _, sp = cached_sector_stance_panel(latest)
    fl = cached_fno_latest()
    return sw.models(sp if level == "sub" else p, cached_cash_lean(latest)[level], cached_delivery_frames(latest)["teach"][level],
                     cached_stance_panel(fl) if fl else None, days, level)


@st.cache_data(ttl=_TTL_EOD, max_entries=400, show_spinner=False)
def _sector_readings(days: tuple, latest: date, sector: str, sub: str, stamp: str) -> dict:
    from src.analytics import sector_weekly as sw
    from src.analytics.sector_stance import _names
    level = "sub" if sub else "sector"
    p, s = _sector_cut(latest, sector, sub)
    if p.empty:
        return {d: {"row": None, "nd": None, "dlv": None, "fno": {}} for d in days}
    fits, fl = _sector_fits(days, latest, level, stamp), cached_fno_latest()
    out = sw.readings(p, s, cached_cash_lean(latest)[level][0], cached_delivery_frames(latest)[level], days, fits, sector, sub)
    fno = sw.futures(cached_stance_panel(fl) if fl else None, s, _names(), days, fits, sector, sub, fl)
    return {d: out[d] | {"fno": fno[d]} for d in days}


@st.cache_data(ttl=_TTL_EOD, max_entries=400, show_spinner=False)
def _sector_positions(days: tuple, latest: date, sector: str, sub: str, stamp: str) -> dict:
    from src.analytics import sector_weekly as sw
    from src.analytics.options_stance import positions_days
    read, fl, want, back = _sector_readings(days, latest, sector, sub, stamp), cached_fno_latest(), {}, {}
    for d in days:
        f = read[d]["fno"]
        mem = sw.members(f, sector, sub)
        if mem:                                           # the files use the name in force that day
            es = sorted({pd.Timestamp(e).date() for e in f["exp"].values()})
            back[d] = {symbol_on(f["fut"][m], d, fl): m for m in mem}
            want[d] = {o: es for o in back[d]}
    got = positions_days(want, counts=False) if want else {}
    if not got and any(e > d for d, w in want.items() for es in w.values() for e in es):
        raise LookupError("no stock option read")         # a failed read is not kept for six hours
    return {d: {(back[d][o], e): r for (o, e), r in got.get(d, {}).items()} for d in days}


@st.cache_data(ttl=_TTL, max_entries=80, show_spinner=False)
def cached_delivery_days(latest: date, lists: tuple) -> dict:
    """{day: delivery stance} of one bucket. `lists` = ((day, ((symbol, weight), ...)), ...): the members of each day."""
    from src.analytics import delivery_stance as ds, sector_stance as sst
    x, by, out = cached_delivery_frames(latest)["x"], {}, {}
    for d, mem in lists:
        by.setdefault(mem, []).append(d)
    names = sst._names() if any(s not in x.columns for mem in by for s, _ in mem) else {}
    for mem, days in by.items():
        b = ds.fixed_basket(x, {s if s in x.columns else names.get(s, s): w for s, w in mem})
        f = ds.frame(pd.DataFrame({"b": b}, index=x.index))
        for d in days:
            out[d] = ds.reads(f, d, cached_delivery_model(d, latest, "sector")).get("b")
    return out


@st.cache_data(ttl=_TTL, max_entries=60)
def cached_index_weights(trade_date: date, symbol: str, members: tuple) -> tuple:
    """({member: index weight %} at the close of `trade_date`, info) -- NSE's file, drifted by price."""
    from src.analytics.index_weights import weights_on
    try:
        return weights_on(symbol, trade_date, members)
    except Exception:                                                  # noqa: BLE001 - order falls back
        return {}, {"source": None, "missing": list(members)}


# ── F&O Trades: stocks whose near + next month stance just turned ──────────────────────────
@st.cache_resource(max_entries=1, show_spinner="Reading every stock's month labels since 2022…")
def cached_turns_frame(latest: date):
    """Joint near + next labels for every F&O stock and session, built once per newest F&O file."""
    from src.analytics import fno_turns as ft
    return ft.joint_frame(cached_stance_panel(latest))


@st.cache_resource(max_entries=4)
def cached_turn_events(latest: date, window: int):
    """Every past turn over `window` sessions, with its 5-session outcome."""
    from src.analytics import fno_turns as ft
    jf = cached_turns_frame(latest)
    return ft.events(jf, window) if jf is not None and len(jf) else pd.DataFrame()


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_turns(trade_date: date, window: int, latest: date) -> pd.DataFrame:
    """The day's turned stocks with the near and next month's pressure (the Futures Analysis model)."""
    from src.analytics import fno_turns as ft
    jf = cached_turns_frame(latest)
    if jf is None or jf.empty:
        return pd.DataFrame()
    t = ft.turns(jf, trade_date, window)
    if t.empty:
        return t
    model, _ = cached_stance_model(trade_date, latest)
    pr = ft.pressures(cached_stance_panel(latest), trade_date, model, t["symbol"])
    t = t.merge(pr, on="symbol", how="left")
    # the futures 'next 1-2 days' row's word (last 5 sessions, all months), as Futures Analysis shows it
    lf = cached_lean_frame(latest)
    if lf is not None and len(lf):
        q = lf.loc[lf["trade_date"] == pd.Timestamp(trade_date), ["symbol", "q5"]]
        t = t.merge(q, on="symbol", how="left")
    else:
        t["q5"] = None
    return t


@st.cache_data(ttl=_TTL, max_entries=40)
def cached_turn_odds(trade_date: date, window: int, latest: date) -> pd.DataFrame:
    from src.analytics import fno_turns as ft
    ev = cached_turn_events(latest, window)
    return ft.kind_odds(ev, trade_date) if len(ev) else pd.DataFrame()


@st.cache_data(ttl=_TTL)
def cached_cash_close(trade_date: date) -> pd.DataFrame:
    """Every EQ stock's close and previous close on `trade_date`, indexed by the day's symbol."""
    from src.data.repository import query_dataframe
    d = query_dataframe("""SELECT symbol, close_price, prev_close FROM daily_data
                           WHERE trade_date = ? AND series = 'EQ'""", [trade_date])
    return d.drop_duplicates("symbol").set_index("symbol") if len(d) else d


@st.cache_resource(max_entries=4)
def cached_turn_counts(latest: date, window: int):
    """Per session, how many stocks sat on each F&O Trades list (the 'usual' a day is compared with)."""
    from src.analytics import fno_turns as ft
    jf = cached_turns_frame(latest)
    return ft.daily_counts(jf, window) if jf is not None and len(jf) else pd.DataFrame()
