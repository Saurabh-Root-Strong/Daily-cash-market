"""
NSE Dashboard — Streamlit entry point.

dashboard.bat runs:  streamlit run src/dashboard/streamlit_app.py
streamlit_app.py is a thin shim that calls main() here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

_LAST_UPDATED_FILE = PROJECT_ROOT / "logs" / "last_updated.txt"


def _read_last_updated() -> str | None:
    """Latest data date for the 'Last fetched' caption — DERIVED from the DB so it can
    never drift from the data. (The old marker file was written only by the scheduler,
    so a manual Refresh advanced the data but left this caption frozen at the prior run.)
    Falls back to the legacy marker file only if the DB query fails."""
    from datetime import date as _date

    def _fmt(d) -> str:
        if hasattr(d, "date"):
            d = d.date()
        return d.strftime("%d %b %Y") + (" (Today)" if d == _date.today() else "")

    try:
        from src.data.repository import query_dataframe
        df = query_dataframe("SELECT MAX(trade_date) AS d FROM daily_data", [])
        if df is not None and not df.empty and df["d"].iloc[0] is not None:
            return _fmt(df["d"].iloc[0])
    except Exception:
        pass
    try:  # legacy fallback: the marker file written by run_daily.bat
        return _fmt(_date.fromisoformat(_LAST_UPDATED_FILE.read_text().strip()[:10]))
    except Exception:
        return None


@st.cache_data(ttl=300)
def _cached_health():
    from src.analytics.data_health import run_health_check
    return run_health_check(lookback_days=10)


def _render_data_health_widget() -> None:
    """Compact sidebar widget showing data completeness for all tables."""
    try:
        h = _cached_health()
    except Exception:
        return

    if h.has_errors:
        overall = ("❌ Data Gaps Detected" if any(s.critical_missing for s in h.error_sources)
                   else "❌ Date Index Broken")
        color   = "#FF4444"
    elif h.warn_sources:
        overall = "⚠️ Minor Lag (Expected)" if not any(s.error for s in h.warn_sources) else "⚠️ Not Fully Checked"
        color   = "#FF9800"
    else:
        overall = "✅ All Data Current"
        color   = "#4CAF50"

    with st.expander(overall, expanded=h.has_errors):
        for s in h.sources.values():
            latest_str = s.latest_date.strftime("%d %b") if s.latest_date else "—"
            if s.level == "ok":
                st.caption(f"✅ {s.label}: {latest_str}")
            elif s.level == "warn":
                st.caption(f"⚠️ {s.label}: {s.problem}")
            else:
                st.markdown(
                    f"<span style='color:#FF4444'>❌ **{s.label}**: {s.problem}</span>",
                    unsafe_allow_html=True,
                )
                if s.fix:
                    st.caption(("Close the dashboard, then run: " if s.hidden_dates else "Run: ") + f"`{s.fix}`")


def _inject_streamlit_secrets() -> None:
    """
    Push Streamlit secrets into os.environ so the rest of the code can read them
    via os.environ.get() regardless of whether it's cloud or local.
    Called once before any other code runs.
    """
    try:
        for key, val in st.secrets.items():
            if isinstance(val, str) and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass   # No secrets file — local mode


_CLOUD_CHECK_INTERVAL = 1800   # re-check for new snapshot every 30 minutes


def _cloud_startup() -> None:
    """
    Cloud mode: ensure the DuckDB snapshot is downloaded and up to date.

    Runs on every app load but only hits GitHub API once per 30 minutes.
    When a new snapshot is detected (your laptop uploaded after the 6:30 PM fetch),
    it re-downloads automatically — no manual "Refresh Data" needed.
    """
    import time as _time
    from src.core.cloud import is_cloud, ensure_database, get_snapshot_info, _CLOUD_DB_PATH
    if not is_cloud():
        return

    now = _time.time()
    last_check = st.session_state.get("_cloud_last_check", 0)
    needs_check = (now - last_check) >= _CLOUD_CHECK_INTERVAL

    if needs_check:
        # Snapshot mtime before — if it changes, a new DB was downloaded
        db_mtime_before = (
            _CLOUD_DB_PATH.stat().st_mtime if _CLOUD_DB_PATH.exists() else 0
        )
        with st.spinner("Checking for latest market data..."):
            ok = ensure_database()
        if not ok:
            st.error(
                "Could not download market data from GitHub Releases. "
                "Check that GITHUB_REPO and GITHUB_TOKEN are set in Streamlit secrets."
            )
            st.stop()
        st.session_state["_cloud_last_check"] = now
        st.session_state["_cloud_db_ready"]   = True
        db_mtime_after = (
            _CLOUD_DB_PATH.stat().st_mtime if _CLOUD_DB_PATH.exists() else 0
        )
        if db_mtime_after != db_mtime_before:
            # New snapshot was downloaded → clear all caches so pages show fresh data
            st.cache_data.clear()
            st.toast("Market data updated! Showing latest data.", icon="✅")

    # Cloud info banner
    info = get_snapshot_info()
    if info["last_updated"] is not None:
        last = info["last_updated"]
        last_str = last.strftime("%d %b %Y") if hasattr(last, "strftime") else str(last)
        st.info(
            f"**Cloud mode** — data as of **{last_str}** ({info['db_size_mb']:.0f} MB snapshot). "
            "Auto-refreshes within 30 min of each evening fetch on the host machine.",
            icon="📱",
        )


def main() -> None:
    st.set_page_config(
        page_title="NSE Daily Cash Market",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Responsive CSS ─────────────────────────────────────────────────────────
    st.markdown("""
<style>
/* ── Phone (≤ 640px): single column, compact padding ───────────────── */
@media screen and (max-width: 640px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        width: 100% !important;
        flex: 1 1 100% !important;
    }
    .main .block-container {
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
        max-width: 100% !important;
    }
    [data-testid="stMetricValue"] > div { font-size: 1.05rem !important; }
    [data-testid="stMetricLabel"] > div { font-size: 0.75rem !important; }
}

/* ── Phablet / small tablet (641–900px): stack everything ──────────── */
@media screen and (min-width: 641px) and (max-width: 900px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .main .block-container {
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
    [data-testid="stMetricValue"] > div { font-size: 1.1rem !important; }
}

/* ── Tablet / laptop with sidebar (901–1200px): 3-per-row max ───────── *
 *  Covers 1024px laptop + open sidebar (~1030px content area),           *
 *  1280px laptop + open sidebar (~1030px content area).                  *
 *  30% min-width → 5-col KPI wraps to 3+2 rows (not 2+2+1).            */
@media screen and (min-width: 901px) and (max-width: 1200px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 30% !important;
        flex: 1 1 30% !important;
    }
}

/* ── Standard laptop / desktop (1201px+): Streamlit defaults apply ──── *
 *  Wide layout + sidebar ≈ 950–1200px content area. No overrides needed. */
</style>
""", unsafe_allow_html=True)

    _inject_streamlit_secrets()   # push secrets → os.environ before anything reads them
    _cloud_startup()               # no-op in local mode; downloads DB snapshot in cloud

    from src.core.config import get_config
    from src.dashboard.cache.queries import cached_available_dates

    # The nightly `src.cli daily` ingest holds DuckDB's single write lock for
    # minutes, and DuckDB lets exactly one process hold the file — so every query
    # here fails for that window. connection.py already retries ~15s, which covers
    # ordinary contention but not a full ingest. Rather than dumping a traceback
    # for an expected operational state, say what is happening and offer a retry.
    from src.data.connection import is_lock_error
    try:
        all_dates = cached_available_dates(limit=500)  # full history (date selector + rotation)
    except Exception as exc:                            # noqa: BLE001 — re-raised below
        if not is_lock_error(exc):
            raise
        st.warning(
            "**Data refresh in progress.** The nightly market-data update is "
            "writing to the database right now, and it takes exclusive access "
            "while it runs. The dashboard will work again as soon as it "
            "finishes — usually a few minutes."
        )
        st.caption(f"Database: `{exc.__class__.__name__}` — waiting on the writer.")
        # No cache clearing here: st.cache_data does not memoise exceptions, so
        # the failed call left nothing behind. Clearing would needlessly discard
        # every good cached result, including the ~20s footprint scan.
        if st.button("🔄 Try again"):
            st.rerun()
        st.stop()

    if not all_dates:
        st.error("No data found. Run `setup.bat` or `python -m src.cli backfill 60` to load data.")
        st.stop()

    available_dates = all_dates[:90]  # most recent 90 for normal date selector

    cfg = get_config()
    default_cr = cfg.analytics.min_turnover_lacs / 100

    with st.sidebar:
        st.header("Controls")

        selected_date = st.selectbox(
            "Trading Date",
            options=available_dates,
            format_func=lambda d: d.strftime("%d %b %Y (%a)"),
            help=(
                "Select a trading date to analyse. "
                "Top of the list = most recent trading day. "
                "All signals, charts and sector data update for the selected date. "
                "Use older dates to review past predictions and see if they were correct."
            ),
        )

        min_turnover_cr = st.slider(
            "Min Traded Value Filter (Cr)",
            min_value=0.0,
            max_value=10.0,
            value=float(default_cr),
            step=0.25,
            help="Hide stocks with traded value below this threshold. 1 Cr = ₹1 Crore",
        )
        min_turnover = min_turnover_cr * 100

        page = st.radio(
            "Page",
            options=[
                "📊 Index Performance",
                "Sector Performance",
                "🔄 Sector Rotation",
                "🎯 Big Players (F&O)",
                "📈 Futures Analysis",
                "📊 Options Analysis",
                "🔁 F&O Trades",
                "📈 Index Tracker",
                "🔮 Index Prediction",
                "🌍 FPI Capital Flow",
                "💰 FII-DII Cash Data",
                "🧾 Bulk & Block Deals",
                "🏦 SLB (Lending & Borrowing)",
                "🧠 Index Prediction Memory",
            ],
            index=0,
        )

        st.divider()

        last_updated = _read_last_updated()
        if last_updated:
            st.caption(f"Last fetched: {last_updated}")
        st.caption(f"History: {len(all_dates)} trading days")

        if st.button(
            "🔄 Refresh Data",
            help=(
                "Fetches latest EOD data from NSE, fills pending prediction outcomes, "
                "then reloads all charts.\n"
                "On Cloud: re-downloads the latest market snapshot from GitHub Releases."
            ),
        ):
            from src.core.cloud import is_cloud, _CLOUD_DB_PATH, _CLOUD_VER_PATH
            if is_cloud():
                st.session_state.pop("_cloud_db_ready", None)
                st.session_state.pop("_cloud_last_check", None)
                for p in [_CLOUD_DB_PATH, _CLOUD_VER_PATH]:
                    try:
                        if p.exists():
                            p.unlink()
                    except Exception:
                        pass
            else:
                # Local: run the SAME full pipeline the 7:30 scheduler runs, so a manual
                # refresh is a COMPLETE substitute for a missed run — fetch + log today's
                # prediction + FII/DII cash + fill outcomes + sector memory + marker.
                # (Previously this called only run_daily_job(), leaving the prediction
                # unlogged and the 'Last fetched' marker stale.)
                with st.spinner("Running daily update — fetch, predictions, outcomes…"):
                    try:
                        from src.cli import run_daily_pipeline
                        run_daily_pipeline()
                    except Exception as _e:
                        st.warning(f"Daily update: {_e}")
            st.cache_data.clear()
            st.rerun()

        # ── Data Health Widget ─────────────────────────────────────────────
        _render_data_health_widget()

    from src.dashboard.views import sector_performance

    if page == "📊 Index Performance":
        from src.dashboard.views import index_performance
        index_performance.render(selected_date)
    elif page == "Sector Performance":
        sector_performance.render(selected_date, float(min_turnover))
    elif page == "🔄 Sector Rotation":
        from src.dashboard.views import sector_rotation
        sector_rotation.render(selected_date, float(min_turnover), all_dates=all_dates)
    elif page == "🎯 Big Players (F&O)":
        from src.dashboard.views import fao_tracker
        fao_tracker.render(selected_date)
    elif page == "📈 Futures Analysis":
        from src.dashboard.views import futures_analysis
        futures_analysis.render(selected_date)
    elif page == "📊 Options Analysis":
        from src.dashboard.views import options_analysis
        options_analysis.render(selected_date)
    elif page == "🔁 F&O Trades":
        from src.dashboard.views import fno_trades
        fno_trades.render(selected_date)
    elif page == "📈 Index Tracker":
        from src.dashboard.views import index_tracker
        index_tracker.render(selected_date)
    elif page == "🔮 Index Prediction":
        from src.dashboard.views import index_prediction
        index_prediction.render(selected_date)
    elif page == "🌍 FPI Capital Flow":
        from src.dashboard.views import fpi_flows
        fpi_flows.render(selected_date)
    elif page == "💰 FII-DII Cash Data":
        from src.dashboard.views import fii_dii_cash
        fii_dii_cash.render(selected_date)
    elif page == "🧾 Bulk & Block Deals":
        from src.dashboard.views import bulk_block_deals
        bulk_block_deals.render(selected_date)
    elif page == "🏦 SLB (Lending & Borrowing)":
        from src.dashboard.views import slb
        slb.render(selected_date)
    elif page == "🧠 Index Prediction Memory":
        from src.dashboard.views import prediction_memory
        prediction_memory.render(selected_date)


if __name__ == "__main__":
    main()
